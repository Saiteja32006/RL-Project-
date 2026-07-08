"""
S20230010011_A3_gui.py
Robot Vacuum RL — Function Approximation & Policy Gradient Visualiser
Imports all agents and env from S20230010011_A3.py (must be in same folder)
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
import threading
import time
import importlib, sys, os

# ── Import everything from the companion training file ───────────
_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from S20230010011_A3 import (
    RobotVacuumEnv,
    FAMonteCarlo, FATDControl, LSTDAgent, REINFORCE, ActorCritic,
    state_features, state_action_features, policy_features,
    softmax, eps_greedy_fa,
    FEATURE_DIM, FEATURE_DIM_QA, N_ACTIONS, DIRT_POSITIONS,
    ALG_COLORS,
)

# ══════════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ══════════════════════════════════════════════════════════════════
BG      = "#0d1b2a"
PANEL   = "#112240"
CARD    = "#1a2f4a"
BORDER  = "#1e3a5f"
ACCENT  = "#64ffda"
ACCENT2 = "#ccd6f6"
MUTED   = "#8892b0"
TEXT    = "#e6f1ff"

C_EMPTY   = "#112240"
C_DIRT    = "#8B5E3C"
C_CLEANED = "#1e3d2f"
C_AGENT   = "#64ffda"
C_START   = "#0f3460"

# ACT info (env doesn't have it as classvar here since we use tuple obs)
ACT_SYMBOL = {0: "↑", 1: "↓", 2: "←", 3: "→", 4: "🧹"}
ACT_NAME   = {0: "Up", 1: "Down", 2: "Left", 3: "Right", 4: "Clean"}

AGENT_CLASSES = [FAMonteCarlo, FATDControl, LSTDAgent, REINFORCE, ActorCritic]

# Group labels for tab header badges
AGENT_GROUP = {
    "FA Monte Carlo": "Function Approx",
    "FA TD(0)":       "Function Approx",
    "LSTD":           "Function Approx",
    "REINFORCE":      "Policy Gradient",
    "Actor-Critic":   "Policy Gradient",
}


# ══════════════════════════════════════════════════════════════════
#  WRAPPER: give every agent a unified interface for the GUI
# ══════════════════════════════════════════════════════════════════
class AgentWrapper:
    """
    Thin adapter so the GUI can call .choose(obs), .step_update(...),
    .reset_episode(), .on_episode_end() on any agent type regardless of
    whether it is FA-based or Policy-Gradient-based.
    """
    def __init__(self, agent):
        self._ag   = agent
        self.name  = agent.name
        self._traj = []     # for MC / REINFORCE episode buffers

    def reset_episode(self):
        self._traj = []

    # ── action selection ─────────────────────────────────────────
    def choose(self, obs):
        ag = self._ag
        if isinstance(ag, (FAMonteCarlo, FATDControl, LSTDAgent)):
            return ag.choose(obs)
        elif isinstance(ag, (REINFORCE, ActorCritic)):
            return ag.choose(obs)
        return 0

    # ── single-step update (called after every env.step) ─────────
    def step_update(self, obs, action, reward, next_obs, done):
        ag = self._ag
        if isinstance(ag, FAMonteCarlo):
            # buffer for MC; update happens at episode end
            self._traj.append((obs, action, reward))

        elif isinstance(ag, FATDControl):
            phi      = state_action_features(obs, action)
            next_a   = ag.choose(next_obs)
            phi_next = state_action_features(next_obs, next_a)
            q_cur    = ag.w @ phi
            q_next   = 0.0 if done else (ag.w @ phi_next)
            td_error = reward + ag.gamma * q_next - q_cur
            ag.w    += ag.alpha * td_error * phi

        elif isinstance(ag, LSTDAgent):
            phi      = state_action_features(obs, action)
            next_a   = ag.choose(next_obs)
            phi_next = state_action_features(next_obs, next_a)
            ag.buf.append((phi.copy(), reward, phi_next.copy(), done))

        elif isinstance(ag, REINFORCE):
            probs = ag.action_probs(obs)
            self._traj.append((obs, action, reward, probs))

        elif isinstance(ag, ActorCritic):
            # One-step AC — update immediately
            probs    = ag.action_probs(obs)
            phi      = state_features(obs)
            phi_next = state_features(next_obs)
            v_cur    = ag.w @ phi
            v_next   = 0.0 if done else (ag.w @ phi_next)
            delta    = reward + ag.gamma * v_next - v_cur
            ag.w    += ag.alpha_critic * delta * phi
            for a2 in range(N_ACTIONS):
                ind = 1.0 if a2 == action else 0.0
                ag.theta[a2] += ag.alpha_actor * delta * (ind - probs[a2]) * phi

    # ── end-of-episode batch updates ─────────────────────────────
    def on_episode_end(self):
        ag = self._ag
        if isinstance(ag, FAMonteCarlo):
            G = 0.0
            visited = set()
            for obs_t, a_t, r_t in reversed(self._traj):
                G = r_t + ag.gamma * G
                key = (obs_t, a_t)
                if key not in visited:
                    visited.add(key)
                    phi   = state_action_features(obs_t, a_t)
                    q_hat = ag.w @ phi
                    ag.w += ag.alpha * (G - q_hat) * phi

        elif isinstance(ag, LSTDAgent):
            if len(ag.buf) > 5000:
                ag.buf = ag.buf[-5000:]
            ag._solve_lstd()

        elif isinstance(ag, REINFORCE):
            G = 0.0
            returns = []
            for _, _, r, _ in reversed(self._traj):
                G = r + ag.gamma * G
                returns.insert(0, G)
            ret_arr = np.array(returns, dtype=np.float64)
            if ret_arr.std() > 1e-8:
                ret_arr = (ret_arr - ret_arr.mean()) / (ret_arr.std() + 1e-8)
            for (obs_t, a_t, _, probs_t), G_t in zip(self._traj, ret_arr):
                phi = policy_features(obs_t)
                for a in range(N_ACTIONS):
                    ind = 1.0 if a == a_t else 0.0
                    ag.theta[a] += ag.alpha * G_t * (ind - probs_t[a]) * phi

        self._traj = []

    # ── Q-value estimates for display ────────────────────────────
    def q_values(self, obs):
        ag = self._ag
        if isinstance(ag, (FAMonteCarlo, FATDControl, LSTDAgent)):
            return [float(ag.w @ state_action_features(obs, a)) for a in range(N_ACTIONS)]
        elif isinstance(ag, (REINFORCE, ActorCritic)):
            probs = ag.action_probs(obs)
            return list(probs)   # show policy probs instead of Q
        return [0.0] * N_ACTIONS

    def q_label(self):
        """Header label for the Q-value panel."""
        if isinstance(self._ag, (REINFORCE, ActorCritic)):
            return "Policy π(a|s) at Robot Position"
        return "Q̂-values at Robot Position"

    # ── parameter access ─────────────────────────────────────────
    def set_alpha(self, v):
        ag = self._ag
        if hasattr(ag, 'alpha'):        ag.alpha = v
        if hasattr(ag, 'alpha_actor'):  ag.alpha_actor  = v * 0.1
        if hasattr(ag, 'alpha_critic'): ag.alpha_critic = v

    def set_gamma(self, v):
        self._ag.gamma = v

    def set_epsilon(self, v):
        if hasattr(self._ag, 'epsilon'):
            self._ag.epsilon = v

    def get_alpha(self):
        ag = self._ag
        if hasattr(ag, 'alpha'):       return ag.alpha
        if hasattr(ag, 'alpha_actor'): return ag.alpha_actor
        return 0.01

    def get_gamma(self):   return self._ag.gamma
    def get_epsilon(self): return getattr(self._ag, 'epsilon', 0.10)

    def has_epsilon(self): return hasattr(self._ag, 'epsilon')


# ══════════════════════════════════════════════════════════════════
#  SINGLE ALGORITHM TAB
# ══════════════════════════════════════════════════════════════════
class AlgoTab(tk.Frame):
    CELL       = 80
    PAD        = 5
    SPEED_MULT = 4

    def __init__(self, master, agent_cls, **kw):
        super().__init__(master, bg=BG, **kw)
        raw_agent   = agent_cls()
        self.agent  = AgentWrapper(raw_agent)
        self.env    = RobotVacuumEnv()
        self.color  = ALG_COLORS[self.agent.name]

        self._obs       = self.env.reset()
        self._action    = 0
        self.episode    = 0
        self.step_n     = 0
        self.ep_reward  = 0
        self.rewards_h  = []
        self.running    = False
        self.paused     = False
        self._stop      = False
        self._thread    = None

        self._build()
        self._redraw()

    # ── BUILD UI ─────────────────────────────────────────────────
    def _build(self):
        left = tk.Frame(self, bg=BG)
        left.pack(side="left", padx=(12, 8), pady=12)

        n   = self.env.size
        csz = n * self.CELL + (n + 1) * self.PAD
        self.canvas = tk.Canvas(left, width=csz, height=csz,
                                bg=PANEL, highlightthickness=1,
                                highlightbackground=BORDER)
        self.canvas.pack()

        leg = tk.Frame(left, bg=BG)
        leg.pack(fill="x", pady=(6, 0))
        for sym, col, txt in [
            ("■", C_AGENT,   "Robot"),
            ("■", C_DIRT,    "Dirt"),
            ("■", C_CLEANED, "Cleaned"),
            ("■", C_START,   "Start"),
        ]:
            tk.Label(leg, text=sym, fg=col, bg=BG,
                     font=("Courier New", 12)).pack(side="left")
            tk.Label(leg, text=f" {txt}  ", fg=MUTED, bg=BG,
                     font=("Courier New", 8)).pack(side="left")

        right = tk.Frame(self, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(0, 12), pady=12)

        # Header with group badge
        hdr = tk.Frame(right, bg=CARD, pady=6, padx=10,
                       highlightthickness=1, highlightbackground=self.color)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(hdr, text=self.agent.name,
                 font=("Courier New", 15, "bold"),
                 fg=self.color, bg=CARD).pack(side="left")
        group = AGENT_GROUP.get(self.agent.name, "")
        badge_col = "#64ffda" if group == "Function Approx" else "#a29bfe"
        tk.Label(hdr, text=f"  [{group}]",
                 font=("Courier New", 9), fg=badge_col, bg=CARD).pack(side="left")
        tk.Label(hdr, text="  Robot Vacuum 5×5",
                 font=("Courier New", 9), fg=MUTED, bg=CARD).pack(side="left")

        # Stats row
        stats = tk.Frame(right, bg=BG)
        stats.pack(fill="x", pady=(0, 8))
        self.s_ep   = self._stat(stats, "Episodes")
        self.s_step = self._stat(stats, "Steps/Ep")
        self.s_rew  = self._stat(stats, "Ep Reward")
        self.s_dirt = self._stat(stats, "Dirt Left")
        self.s_act  = self._stat(stats, "Action")

        # Hyperparams
        hp = self._section(right, "Hyperparameters")
        hp.pack(fill="x", pady=(0, 6))
        self.v_alpha   = self._slider(hp, "α  alpha",   0.001, 0.5,  self.agent.get_alpha())
        self.v_gamma   = self._slider(hp, "γ  gamma",   0.5,   1.0,  self.agent.get_gamma())
        if self.agent.has_epsilon():
            self.v_epsilon = self._slider(hp, "ε  epsilon", 0.01, 0.5, self.agent.get_epsilon())
        else:
            self.v_epsilon = None

        # Buttons
        bf = tk.Frame(right, bg=BG)
        bf.pack(fill="x", pady=(0, 8))
        self.btn_run   = self._btn(bf, "▶ Run",    ACCENT,    self._run)
        self.btn_pause = self._btn(bf, "⏸ Pause",  ACCENT2,   self._pause)
        self.btn_step  = self._btn(bf, "⏭ Step",   "#ffd93d", self._step_once)
        self.btn_reset = self._btn(bf, "↺ Reset",  "#ff6b6b", self._reset)
        for b in (self.btn_run, self.btn_pause, self.btn_step, self.btn_reset):
            b.pack(side="left", padx=3)

        # Reward chart
        chart_sec = self._section(right, "Episode Reward History")
        chart_sec.pack(fill="both", expand=True)
        self.chart = tk.Canvas(chart_sec, bg=CARD, height=120, highlightthickness=0)
        self.chart.pack(fill="both", expand=True, padx=4, pady=4)

        # Q-value / policy table
        qlabel = self.agent.q_label()
        qsec = self._section(right, qlabel)
        qsec.pack(fill="x", pady=(6, 0))
        self.q_lbls = {}
        qf = tk.Frame(qsec, bg=CARD)
        qf.pack(fill="x", padx=6, pady=4)
        for idx, (a, sym, nm) in enumerate([(0, "↑", "Up"), (1, "↓", "Down"),
                                             (2, "←", "Left"), (3, "→", "Right"),
                                             (4, "🧹", "Clean")]):
            tk.Label(qf, text=f"{sym} {nm}", fg=MUTED, bg=CARD,
                     font=("Courier New", 9), width=9, anchor="w"
                     ).grid(row=idx // 3, column=(idx % 3) * 2, sticky="w", padx=4, pady=1)
            lbl = tk.Label(qf, text="0.000", fg=self.color,
                           font=("Courier New", 9, "bold"), bg=CARD, width=7)
            lbl.grid(row=idx // 3, column=(idx % 3) * 2 + 1, sticky="w")
            self.q_lbls[a] = lbl

    # ── HELPERS ──────────────────────────────────────────────────
    def _section(self, parent, title):
        f = tk.Frame(parent, bg=CARD, highlightthickness=1,
                     highlightbackground=BORDER)
        tk.Label(f, text=title, fg=self.color, bg=CARD,
                 font=("Courier New", 9, "bold"), anchor="w",
                 padx=8, pady=3).pack(fill="x")
        tk.Frame(f, bg=BORDER, height=1).pack(fill="x")
        return f

    def _stat(self, parent, label):
        box = tk.Frame(parent, bg=CARD, padx=10, pady=6,
                       highlightthickness=1, highlightbackground=BORDER)
        box.pack(side="left", expand=True, fill="x", padx=3)
        tk.Label(box, text=label, fg=MUTED, bg=CARD,
                 font=("Courier New", 8)).pack()
        lbl = tk.Label(box, text="—", fg=TEXT, bg=CARD,
                       font=("Courier New", 11, "bold"))
        lbl.pack()
        return lbl

    def _slider(self, parent, label, mn, mx, val):
        var = tk.DoubleVar(value=val)
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", padx=8, pady=2)
        tk.Label(row, text=label, fg=MUTED, bg=CARD,
                 font=("Courier New", 9), width=11, anchor="w").pack(side="left")
        tk.Scale(row, from_=mn, to=mx, resolution=0.001, orient="horizontal",
                 variable=var, bg=CARD, fg=self.color, troughcolor=BORDER,
                 highlightthickness=0, length=130,
                 showvalue=False).pack(side="left")
        tk.Label(row, textvariable=var, fg=TEXT, bg=CARD,
                 font=("Courier New", 9), width=6).pack(side="left")
        return var

    def _btn(self, parent, text, fg, cmd):
        return tk.Button(parent, text=text, fg=fg, bg=PANEL,
                         font=("Courier New", 9, "bold"),
                         activebackground=BORDER, activeforeground=fg,
                         relief="flat", cursor="hand2", padx=8, pady=4,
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

                if pos == (rx, ry):       bg = C_AGENT
                elif pos in dirt_set:      bg = C_DIRT
                elif pos in self.env._initial_dirt: bg = C_CLEANED
                elif pos == self.env.start: bg = C_START
                else:                      bg = C_EMPTY

                self.canvas.create_rectangle(x1, y1, x2, y2,
                                             fill=bg, outline=BORDER, width=1)
                self.canvas.create_text(x1 + 5, y1 + 5, text=f"({i},{j})",
                                        anchor="nw", fill=MUTED,
                                        font=("Courier New", 6))

                if pos in dirt_set:
                    self.canvas.create_text(x1 + C // 2, y1 + C // 2,
                                            text="💩", font=("Segoe UI Emoji", 18))
                elif pos == (rx, ry):
                    self.canvas.create_text(x1 + C // 2, y1 + C // 2,
                                            text="🤖", font=("Segoe UI Emoji", 22))
                elif pos in self.env._initial_dirt and pos not in dirt_set:
                    self.canvas.create_text(x1 + C // 2, y1 + C // 2,
                                            text="✓", fill=ACCENT,
                                            font=("Courier New", 16, "bold"))

                # Best action arrow for non-agent cells
                if pos != (rx, ry):
                    obs_for_arrow = (i, j, frozenset(dirt_set))
                    qv = self.agent.q_values(obs_for_arrow)
                    best = int(np.argmax(qv))
                    self.canvas.create_text(x2 - 8, y2 - 8,
                                            text=ACT_SYMBOL[best],
                                            fill=MUTED,
                                            font=("Courier New", 11))

        self.s_ep.config(text=str(self.episode))
        self.s_step.config(text=str(self.step_n))
        rc = "#4ecca3" if self.ep_reward >= 0 else "#ff6b6b"
        self.s_rew.config(text=str(self.ep_reward), fg=rc)
        self.s_dirt.config(text=str(len(self.env.dirt)))
        self.s_act.config(text=ACT_SYMBOL.get(self._action, "—"))

        qv = self.agent.q_values(self._obs)
        best_q = max(qv)
        for a in range(N_ACTIONS):
            col = self.color if qv[a] == best_q else ACCENT2
            self.q_lbls[a].config(text=f"{qv[a]:+.3f}", fg=col)

    def _draw_chart(self):
        c    = self.chart
        c.delete("all")
        w    = c.winfo_width()  or 300
        h    = c.winfo_height() or 120
        data = self.rewards_h[-60:]
        if len(data) < 2:
            return
        mn, mx = min(data), max(data)
        rng = (mx - mn) if mx != mn else 1
        pts = []
        for i, v in enumerate(data):
            px = 10 + i * (w - 20) / (len(data) - 1)
            py = h - 10 - (v - mn) / rng * (h - 20)
            pts.append((px, py))
        zero_y = h - 10 - (0 - mn) / rng * (h - 20)
        c.create_line(10, zero_y, w - 10, zero_y, fill=BORDER, dash=(4, 3), width=1)
        for i in range(len(pts) - 1):
            c.create_line(*pts[i], *pts[i + 1], fill=self.color, width=2, smooth=True)
        lx, ly = pts[-1]
        c.create_oval(lx - 3, ly - 3, lx + 3, ly + 3, fill=self.color, outline="")
        c.create_text(lx, ly - 10, text=str(self.rewards_h[-1]),
                      fill=TEXT, font=("Courier New", 7))
        c.create_text(10, h - 4, text=f"ep:{self.episode - len(data) + 1}",
                      anchor="w", fill=MUTED, font=("Courier New", 7))
        c.create_text(w - 10, h - 4, text=f"ep:{self.episode}",
                      anchor="e", fill=MUTED, font=("Courier New", 7))

    # ── TRAINING ─────────────────────────────────────────────────
    def _sync_params(self):
        self.agent.set_alpha(self.v_alpha.get())
        self.agent.set_gamma(self.v_gamma.get())
        if self.v_epsilon is not None:
            self.agent.set_epsilon(self.v_epsilon.get())

    def _run_episode(self):
        self._sync_params()
        obs = self.env.reset()
        self._obs      = obs
        self.step_n    = 0
        self.ep_reward = 0
        self.agent.reset_episode()
        done = False

        while not done and not self._stop:
            while self.paused and not self._stop:
                time.sleep(0.03)
            action = self.agent.choose(obs)
            self._action = action
            next_obs, reward, done = self.env.step(action)
            self.agent.step_update(obs, action, reward, next_obs, done)
            obs            = next_obs
            self._obs      = obs
            self.step_n   += 1
            self.ep_reward += reward
            self.after(0, self._redraw)
            time.sleep(0.05 / self.SPEED_MULT)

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
        self.btn_pause.config(text="▶ Resume" if self.paused else "⏸ Pause")

    def _step_once(self):
        if self.running:
            return
        self._sync_params()
        action = self.agent.choose(self._obs)
        self._action = action
        next_obs, reward, done = self.env.step(action)
        self.agent.step_update(self._obs, action, reward, next_obs, done)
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
        # Re-create the underlying agent
        new_raw         = type(self.agent._ag)()
        self.agent      = AgentWrapper(new_raw)
        self._obs       = self.env.reset()
        self._action    = 0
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
        self.title("Robot Vacuum RL — FA & Policy Gradient Visualiser")
        self.configure(bg=BG)
        self.resizable(True, True)
        self._build()

    def _build(self):
        # Header
        hdr = tk.Frame(self, bg=BG, pady=10)
        hdr.pack(fill="x", padx=20)
        tk.Label(hdr, text="🤖  Robot Vacuum",
                 font=("Courier New", 20, "bold"),
                 fg=ACCENT, bg=BG).pack(side="left")
        tk.Label(hdr, text="  FA & Policy Gradient RL  |  4× Speed",
                 font=("Courier New", 11), fg=MUTED, bg=BG).pack(side="left")
        tk.Label(hdr, text="Sai Teja Ala | S20230010011",
                 font=("Courier New", 9), fg=MUTED, bg=BG).pack(side="right")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20)

        # Group label bar
        grp_bar = tk.Frame(self, bg=PANEL, pady=4)
        grp_bar.pack(fill="x", padx=10)
        tk.Label(grp_bar,
                 text="  ── Function Approximation ──  FA Monte Carlo  ·  FA TD(0)  ·  LSTD   "
                      "│   ── Policy Gradient ──  REINFORCE  ·  Actor-Critic",
                 font=("Courier New", 8), fg=MUTED, bg=PANEL).pack(side="left")

        # Notebook
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=PANEL, foreground=MUTED,
                        font=("Courier New", 10, "bold"),
                        padding=[12, 6], borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", CARD)],
                  foreground=[("selected", ACCENT)])

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=10)

        self.tabs = []
        for cls in AGENT_CLASSES:
            tab = AlgoTab(nb, cls)
            nb.add(tab, text=f"  {cls.name}  ")
            self.tabs.append(tab)

        # Status bar
        bar = tk.Frame(self, bg=PANEL, pady=4)
        bar.pack(fill="x", side="bottom")
        tk.Label(
            bar,
            text="▶ Run  |  ⏸ Pause  |  ⏭ Step-through  |  ↺ Reset   "
                 "Reward: +10 clean  −1 move  −5 wall  +50 all done   "
                 "Policy Gradient tabs show π(a|s) instead of Q̂(s,a)",
            font=("Courier New", 8), fg=MUTED, bg=PANEL
        ).pack()

    def _on_close(self):
        for t in self.tabs:
            t.stop()
        self.destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app._on_close)
    app.mainloop()