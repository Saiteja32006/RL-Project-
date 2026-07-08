"""
gridworld_gui.py
================
Assignment 2 — Robot Vacuum RL | GUI Visualiser
All 6 algorithms imported from rl_algorithms.py

IMPORTANT: Keep both files in the same folder.
Run: python gridworld_gui.py

Author: Sai Teja Ala | S20230010011 | IIIT Sri City
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
import threading
import time

# ── All algorithms and environment come from the algorithm module ──
from rl_algorithms import (
    RobotVacuumEnv,
    AGENTS,
    get_q,
    MAX_STEPS_PER_EPISODE,
)

# ══════════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════════
BG      = "#0d1b2a"
PANEL   = "#112240"
CARD    = "#1a2f4a"
BORDER  = "#1e3a5f"
ACCENT  = "#64ffda"
ACCENT2 = "#ccd6f6"
MUTED   = "#8892b0"
TEXT    = "#e6f1ff"

C_EMPTY   = "#0f2137"
C_DIRT    = "#7a4a28"
C_CLEANED = "#1a3d2b"
C_AGENT   = "#64ffda"
C_START   = "#0f3460"

ALG_COLORS = {
    "Monte Carlo":   "#ff6b6b",
    "TD(0)":         "#ffd93d",
    "TD(lambda)":    "#74b9ff",
    "GLIE":          "#55efc4",
    "SARSA":         "#a29bfe",
    "SARSA(lambda)": "#fd79a8",
}


# ══════════════════════════════════════════════════════════════════
#  ALGORITHM TAB  — one independent tab per agent
#  All drawing, controls, and training are the same across tabs.
#  The only difference is the agent class injected at construction.
# ══════════════════════════════════════════════════════════════════

class AlgoTab(tk.Frame):
    CELL    = 76          # grid cell size in pixels
    PAD     = 5           # padding between cells
    BASE_DT = 0.18        # sleep per step at 1x speed (seconds)

    def __init__(self, master, agent_cls, speed_var, **kw):
        super().__init__(master, bg=BG, **kw)
        self.agent_cls = agent_cls
        self.agent     = agent_cls()
        self.env       = RobotVacuumEnv()
        self.color     = ALG_COLORS.get(self.agent.name, ACCENT)
        self.speed_var = speed_var   # shared DoubleVar from App

        # runtime state
        self._obs      = self.env.reset()
        self._action   = 0
        self.episode   = 0
        self.step_n    = 0
        self.ep_reward = 0
        self.rewards_h = []
        self.running   = False
        self.paused    = False
        self._stop     = False
        self._thread   = None

        self._build()
        self.after(80, self._redraw)

    # ── BUILD UI ─────────────────────────────────────────────────

    def _build(self):
        # left panel: animated grid
        left = tk.Frame(self, bg=BG)
        left.pack(side="left", padx=(10, 6), pady=10)

        n   = self.env.size
        csz = n * self.CELL + (n + 1) * self.PAD
        self.canvas = tk.Canvas(left, width=csz, height=csz, bg=PANEL,
                                highlightthickness=2,
                                highlightbackground=self.color)
        self.canvas.pack()

        # colour legend
        leg = tk.Frame(left, bg=BG)
        leg.pack(fill="x", pady=(5, 0))
        for sym, col, lbl in [
                ("#", C_AGENT,   "Robot"),
                ("*", C_DIRT,    "Dirt"),
                ("~", C_CLEANED, "Cleaned"),
                ("S", C_START,   "Start")]:
            tk.Label(leg, text=sym, fg=col, bg=BG,
                     font=("Courier New", 11)).pack(side="left")
            tk.Label(leg, text=f" {lbl}  ", fg=MUTED, bg=BG,
                     font=("Courier New", 8)).pack(side="left")

        # right panel: controls, stats, chart, Q-table
        right = tk.Frame(self, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

        # algo header
        hdr = tk.Frame(right, bg=CARD, pady=5, padx=10,
                       highlightthickness=1, highlightbackground=self.color)
        hdr.pack(fill="x", pady=(0, 6))
        tk.Label(hdr, text=self.agent.name,
                 font=("Courier New", 14, "bold"),
                 fg=self.color, bg=CARD).pack(side="left")
        self.lbl_eps = tk.Label(hdr, text="", fg=MUTED, bg=CARD,
                                font=("Courier New", 9))
        self.lbl_eps.pack(side="right")

        # stat boxes
        sf = tk.Frame(right, bg=BG)
        sf.pack(fill="x", pady=(0, 6))
        self.s_ep   = self._sbox(sf, "Episodes")
        self.s_step = self._sbox(sf, "Steps")
        self.s_rew  = self._sbox(sf, "Ep Reward")
        self.s_dirt = self._sbox(sf, "Dirt Left")
        self.s_act  = self._sbox(sf, "Action")

        # hyperparameter sliders
        hp = self._section(right, "Hyperparameters")
        hp.pack(fill="x", pady=(0, 5))
        self.v_alpha   = self._slider(hp, "alpha  (a)", 0.01, 1.0, 0.1)
        self.v_gamma   = self._slider(hp, "gamma  (g)", 0.10, 1.0, 0.9)
        self.v_epsilon = None
        self.v_lambda  = None
        if self.agent.name != "GLIE":          # GLIE auto-decays epsilon
            self.v_epsilon = self._slider(hp, "epsilon(e)", 0.01, 0.5, 0.1)
        if self.agent.name in ("TD(lambda)", "SARSA(lambda)"):
            self.v_lambda  = self._slider(hp, "lambda (l)", 0.00, 1.0, 0.8)

        # control buttons
        bf = tk.Frame(right, bg=BG)
        bf.pack(fill="x", pady=(0, 6))
        self.btn_run   = self._btn(bf, "Run",    ACCENT,    self._run)
        self.btn_pause = self._btn(bf, "Pause",  ACCENT2,   self._pause)
        self.btn_step  = self._btn(bf, "Step",   "#ffd93d", self._step_once)
        self.btn_reset = self._btn(bf, "Reset",  "#ff6b6b", self._reset)
        for b in (self.btn_run, self.btn_pause, self.btn_step, self.btn_reset):
            b.pack(side="left", padx=3)

        # reward sparkline chart
        rc = self._section(right, "Episode Reward  (last 80)")
        rc.pack(fill="x", pady=(0, 5))
        self.chart = tk.Canvas(rc, bg=CARD, height=110, highlightthickness=0)
        self.chart.pack(fill="x", padx=4, pady=4)

        # Q-value table
        qc = self._section(right, "Q-values at Robot State")
        qc.pack(fill="x")
        self.q_lbls = {}
        qf = tk.Frame(qc, bg=CARD)
        qf.pack(fill="x", padx=6, pady=4)
        entries = [(0,"^","Up"),(1,"v","Down"),(2,"<","Left"),
                   (3,">","Right"),(4,"o","Clean")]
        for idx, (a, arr, nm) in enumerate(entries):
            r, c = divmod(idx, 3)
            tk.Label(qf, text=f"{arr} {nm}", fg=MUTED, bg=CARD,
                     font=("Courier New", 9), width=9, anchor="w"
                     ).grid(row=r, column=c*2, sticky="w", padx=3, pady=1)
            lbl = tk.Label(qf, text="0.000", fg=self.color,
                           font=("Courier New", 9, "bold"), bg=CARD, width=7)
            lbl.grid(row=r, column=c*2+1, sticky="w")
            self.q_lbls[a] = lbl

    # ── WIDGET HELPERS ───────────────────────────────────────────

    def _section(self, parent, title):
        f = tk.Frame(parent, bg=CARD, highlightthickness=1,
                     highlightbackground=BORDER)
        tk.Label(f, text=title, fg=self.color, bg=CARD,
                 font=("Courier New", 9, "bold"),
                 anchor="w", padx=8, pady=2).pack(fill="x")
        tk.Frame(f, bg=BORDER, height=1).pack(fill="x")
        return f

    def _sbox(self, parent, label):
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
                 highlightthickness=0, length=115, showvalue=False
                 ).pack(side="left")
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
        n  = self.env.size
        C, P = self.CELL, self.PAD
        rx, ry, dirt_set = self._obs

        for i in range(n):
            for j in range(n):
                x1 = P + j * (C + P)
                y1 = P + i * (C + P)
                x2, y2 = x1 + C, y1 + C
                pos = (i, j)

                if   pos == (rx, ry):                bg = C_AGENT
                elif pos in dirt_set:                bg = C_DIRT
                elif pos in self.env._initial_dirt:  bg = C_CLEANED
                elif pos == self.env.start:          bg = C_START
                else:                                bg = C_EMPTY

                self.canvas.create_rectangle(x1, y1, x2, y2,
                                             fill=bg, outline=BORDER, width=1)
                self.canvas.create_text(x1+4, y1+4, text=f"({i},{j})",
                                        anchor="nw", fill=MUTED,
                                        font=("Courier New", 6))

                if pos == (rx, ry):
                    self.canvas.create_text(x1+C//2, y1+C//2, text="[R]",
                                            fill=BG, font=("Courier New", 13, "bold"))
                elif pos in dirt_set:
                    self.canvas.create_text(x1+C//2, y1+C//2, text="*",
                                            fill="#ffcc80",
                                            font=("Courier New", 22, "bold"))
                elif pos in self.env._initial_dirt:
                    self.canvas.create_text(x1+C//2, y1+C//2, text="OK",
                                            fill=ACCENT,
                                            font=("Courier New", 12, "bold"))
                elif pos == self.env.start and pos != (rx, ry):
                    self.canvas.create_text(x1+C//2, y1+C//2, text="S",
                                            fill=ACCENT2,
                                            font=("Courier New", 11, "bold"))

                # best-Q arrow on non-agent cells
                if pos != (rx, ry):
                    ks   = (i, j, frozenset(dirt_set))
                    best = int(np.argmax(
                        [get_q(self.agent.Q, ks, a) for a in range(5)]))
                    self.canvas.create_text(
                        x2-7, y2-7,
                        text=RobotVacuumEnv.ACT_ARROW[best],
                        fill=MUTED, font=("Courier New", 10))

        # stat labels
        self.s_ep.config(text=str(self.episode))
        self.s_step.config(text=str(self.step_n))
        self.s_rew.config(text=str(self.ep_reward),
                          fg="#4ecca3" if self.ep_reward >= 0 else "#ff6b6b")
        self.s_dirt.config(text=str(len(self.env.dirt)))
        self.s_act.config(
            text=RobotVacuumEnv.ACT_ARROW.get(self._action, "-"))

        # epsilon display
        if self.agent.name == "GLIE":
            self.lbl_eps.config(
                text=f"eps = 1/k = {self.agent.current_epsilon():.4f}")
        elif self.v_epsilon:
            self.lbl_eps.config(text=f"eps = {self.v_epsilon.get():.2f}")

        # Q-value table
        bq = max(get_q(self.agent.Q, self._obs, a) for a in range(5))
        for a in range(5):
            q = get_q(self.agent.Q, self._obs, a)
            self.q_lbls[a].config(
                text=f"{q:+.3f}",
                fg=self.color if q == bq else ACCENT2)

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
            c.create_line(12, py(0), w-12, py(0), fill=BORDER, dash=(3, 3))

        for i in range(len(data) - 1):
            x0, y0 = px(i),   py(data[i])
            x1, y1 = px(i+1), py(data[i+1])
            c.create_line(x0, y0, x1, y1, fill=self.color, width=2)
            c.create_polygon(x0, y0, x1, y1, x1, h-8, x0, h-8,
                             fill=self.color, outline="", stipple="gray25")

        lx, ly = px(len(data)-1), py(data[-1])
        c.create_oval(lx-4, ly-4, lx+4, ly+4, fill=self.color, outline="")
        c.create_text(lx, ly-11, text=str(data[-1]),
                      fill=TEXT, font=("Courier New", 7))
        c.create_text(12,   h-3, text=f"ep {self.episode-len(data)+1}",
                      anchor="w", fill=MUTED, font=("Courier New", 7))
        c.create_text(w-12, h-3, text=f"ep {self.episode}",
                      anchor="e", fill=MUTED, font=("Courier New", 7))
        c.create_text(w//2, 6,
                      text=f"best:{max(data)}  avg:{int(np.mean(data))}",
                      fill=MUTED, font=("Courier New", 7))

    # ── TRAINING ─────────────────────────────────────────────────

    def _sync_params(self):
        """Push current slider values into the agent."""
        self.agent.alpha = self.v_alpha.get()
        self.agent.gamma = self.v_gamma.get()
        if self.v_epsilon:
            self.agent.epsilon = self.v_epsilon.get()
        if self.v_lambda:
            self.agent.lmbda = self.v_lambda.get()

    def _sleep(self):
        """Sleep for one step duration based on current speed setting."""
        time.sleep(self.BASE_DT / max(float(self.speed_var.get()), 1.0))

    def _run_live(self):
        """
        Animated episode loop — runs in a background thread.
        Different from run_episode() in rl_algorithms because it must
        yield control to tkinter after every step for live rendering.
        """
        self._sync_params()
        obs = self.env.reset()
        self._obs      = obs
        self.step_n    = 0
        self.ep_reward = 0
        self.agent.reset_episode()

        for _ in range(MAX_STEPS_PER_EPISODE):
            if self._stop:
                break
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

            self.after(0, self._redraw)   # schedule GUI update on main thread
            self._sleep()

            if done:
                break

        self.agent.on_episode_end()
        self.episode += 1
        self.rewards_h.append(self.ep_reward)
        self.after(0, self._draw_chart)

    def _loop(self):
        """Background thread: keeps running episodes until stopped."""
        self._stop = False
        while self.running and not self._stop:
            self._run_live()
            time.sleep(0.03)
        self.running = False

    # ── BUTTON CALLBACKS ─────────────────────────────────────────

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
        """Execute one action manually (only when not auto-running)."""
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
            self._draw_chart()
            self._obs      = self.env.reset()
            self.step_n    = 0
            self.ep_reward = 0
            self.agent.reset_episode()
        self._redraw()

    def _reset(self):
        """Stop training and wipe the agent's learned Q-table."""
        self.running   = False
        self._stop     = True
        self.paused    = False
        self.episode   = 0
        self.step_n    = 0
        self.ep_reward = 0
        self.rewards_h = []
        self.agent     = self.agent_cls()   # fresh agent, Q-table cleared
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
        self.title(
            "Robot Vacuum RL  —  Assignment 2  |  "
            "Model-Free Prediction & Control")
        self.configure(bg=BG)
        self.resizable(True, True)
        self._build()

    def _build(self):
        # ── header ──────────────────────────────────────────────
        hdr = tk.Frame(self, bg=BG, pady=8)
        hdr.pack(fill="x", padx=16)
        tk.Label(hdr, text="Robot Vacuum  RL",
                 font=("Courier New", 18, "bold"),
                 fg=ACCENT, bg=BG).pack(side="left")
        tk.Label(hdr,
                 text="  Model-Free Prediction & Control  |  "
                      "Assignment 2  |  IIIT Sri City",
                 font=("Courier New", 10), fg=MUTED, bg=BG).pack(side="left")
        tk.Label(hdr, text="Sai Teja Ala  |  S20230010011",
                 font=("Courier New", 9), fg=MUTED, bg=BG).pack(side="right")

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=16)

        # ── global speed bar (shared by all tabs) ───────────────
        spd = tk.Frame(self, bg=PANEL, pady=6)
        spd.pack(fill="x", padx=16, pady=(6, 0))
        tk.Label(spd, text="Training Speed:",
                 font=("Courier New", 10, "bold"),
                 fg=ACCENT, bg=PANEL).pack(side="left", padx=(10, 8))

        self.speed_var = tk.DoubleVar(value=4.0)

        for label, val in [("2x", 2), ("4x", 4), ("8x", 8),
                            ("16x", 16), ("32x", 32), ("40x", 40)]:
            tk.Button(spd, text=label, fg=ACCENT, bg=CARD,
                      font=("Courier New", 9, "bold"),
                      activebackground=BORDER, activeforeground=ACCENT,
                      relief="flat", cursor="hand2", padx=6, pady=2,
                      command=lambda v=val: self.speed_var.set(v),
                      highlightthickness=1, highlightbackground=BORDER
                      ).pack(side="left", padx=2)

        tk.Scale(spd, from_=2, to=40, resolution=1, orient="horizontal",
                 variable=self.speed_var, bg=PANEL, fg=ACCENT,
                 troughcolor=BORDER, highlightthickness=0,
                 length=180, showvalue=False).pack(side="left", padx=(8, 2))

        self._spd_lbl = tk.Label(spd, text="4x", fg=TEXT, bg=PANEL,
                                  font=("Courier New", 11, "bold"), width=4)
        self._spd_lbl.pack(side="left")
        self.speed_var.trace_add(
            "write",
            lambda *_: self._spd_lbl.config(
                text=f"{int(self.speed_var.get())}x"))

        tk.Label(spd,
                 text="  +10 clean | +50 all done | -1 move | "
                      "-5 wall | -2 useless",
                 font=("Courier New", 8), fg=MUTED, bg=PANEL
                 ).pack(side="right", padx=10)

        # ── notebook — one tab per algorithm ────────────────────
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

        # ── status bar ──────────────────────────────────────────
        sbar = tk.Frame(self, bg=PANEL, pady=3)
        sbar.pack(fill="x", side="bottom")
        tk.Label(
            sbar,
            text="Run | Pause/Resume | Step (manual step) | Reset    "
                 "State = (row, col, dirt_frozenset)    "
                 "GLIE: eps=1/k  ->  proven convergence to Q*",
            font=("Courier New", 8), fg=MUTED, bg=PANEL).pack()

    def _on_close(self):
        for t in self.tabs:
            t.stop()
        self.destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app._on_close)
    app.mainloop()