"""
Petri Net Simulation — Producer-Consumer System
================================================
Enhanced with real-time matplotlib visualization.
 
Dependency: pip install matplotlib
"""
 
import time
import math
import matplotlib
matplotlib.use("TkAgg")           # interactive window; change to "Agg" to save PNGs instead
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch
from matplotlib.animation import FuncAnimation
import matplotlib.patheffects as pe
 
 
# ══════════════════════════════════════════════════════════════════════════════
# PetriNet — data model
# ══════════════════════════════════════════════════════════════════════════════
 
class PetriNet:
    """
    Places:
        P1 — Raw materials / producer resources  (initial: 5)
        P2 — Buffer (shared, max 3)              (initial: 0)
        P3 — Consumed items counter              (initial: 0)
 
    Transitions:
        T1 — Produce : P1 → P2   (enabled when P1>0 and P2<buffer_limit)
        T2 — Consume : P2 → P3   (enabled when P2>0)
    """
 
    def __init__(self, p1: int = 5, p2: int = 0, p3: int = 0,
                 buffer_limit: int = 3):
        self.places = {"P1": p1, "P2": p2, "P3": p3}
        self.buffer_limit = buffer_limit
 
    # ── Enabling guards ──────────────────────────────────────────────────────
    def is_t1_enabled(self) -> bool:
        return self.places["P1"] > 0 and self.places["P2"] < self.buffer_limit
 
    def is_t2_enabled(self) -> bool:
        return self.places["P2"] > 0
 
    # ── Firing ───────────────────────────────────────────────────────────────
    def fire_t1(self) -> bool:
        if self.is_t1_enabled():
            self.places["P1"] -= 1
            self.places["P2"] += 1
            return True
        return False
 
    def fire_t2(self) -> bool:
        if self.is_t2_enabled():
            self.places["P2"] -= 1
            self.places["P3"] += 1
            return True
        return False
 
    def state_snapshot(self) -> dict:
        return dict(self.places)
 
    def __repr__(self) -> str:
        return (f"PetriNet(P1={self.places['P1']}, "
                f"P2={self.places['P2']}/{self.buffer_limit}, "
                f"P3={self.places['P3']})")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# Layout constants  (all coordinates in axes units 0–10)
# ══════════════════════════════════════════════════════════════════════════════
 
# Place centres  {name: (x, y)}
PLACE_POS = {
    "P1": (1.2, 5.0),
    "P2": (5.0, 5.0),
    "P3": (8.8, 5.0),
}
 
# Transition centres  {name: (x, y)}
TRANS_POS = {
    "T1": (3.1, 5.0),
    "T2": (6.9, 5.0),
}
 
# Arcs: (source, target)
ARCS = [
    ("P1", "T1"),
    ("T1", "P2"),
    ("P2", "T2"),
    ("T2", "P3"),
]
 
PLACE_RADIUS   = 0.55          # circle radius
TRANS_W, TRANS_H = 0.55, 0.90  # transition rectangle half-width / half-height
 
# Colour palette
COL = {
    "place_face":  "#1a3a6b",
    "place_edge":  "#60a5fa",
    "trans_idle":  "#1e3a8a",
    "trans_edge":  "#60a5fa",
    "trans_fire":  "#f59e0b",   # highlight when firing
    "trans_dead":  "#7f1d1d",
    "token":       "#fbbf24",
    "arc":         "#94a3b8",
    "arc_active":  "#60a5fa",
    "text_main":   "white",
    "text_dim":    "#94a3b8",
    "bg":          "#0f172a",
    "panel_bg":    "#1e293b",
    "dead_text":   "#ef4444",
    "ok_text":     "#4ade80",
}
 
MAX_TOKENS_DOTS = 5   # show dots up to this count; above → show number
 
 
# ══════════════════════════════════════════════════════════════════════════════
# Simulation class — logic + visualization
# ══════════════════════════════════════════════════════════════════════════════
 
class Simulation:
    """
    Drives the Petri Net step-by-step.
 
    Public methods:
        run_step()              → execute one step, return record dict
        run_simulation(n)       → run up to n steps with console output
        get_statistics()        → summary dict
        get_history()           → list of step records
        draw()                  → create / refresh the matplotlib figure
        run_with_visualization()→ run_simulation + live matplotlib updates
    """
 
    def __init__(self, petri_net: PetriNet, delay: float = 0.8):
        self.net   = petri_net
        self.delay = delay
 
        self.history          : list  = []
        self.step_count       : int   = 0
        self.items_produced   : int   = 0
        self.items_consumed   : int   = 0
        self.deadlock_detected: bool  = False
 
        # matplotlib handles (populated by draw())
        self._fig  = None
        self._ax   = None
        self._ax_log = None
 
        # last fired transitions (for highlight)
        self._last_t1 = False
        self._last_t2 = False
 
        # console log lines for the info panel
        self._log_lines: list = []
 
    # ── Core simulation logic ─────────────────────────────────────────────────
 
    def run_step(self) -> dict:
        """Execute one simulation step. Returns a record dict."""
        self.step_count += 1
        state_before = self.net.state_snapshot()
 
        t1_fired = False
        t2_fired = False
 
        if self.net.is_t1_enabled():
            self.net.fire_t1()
            t1_fired = True
            self.items_produced += 1
 
        if self.net.is_t2_enabled():
            self.net.fire_t2()
            t2_fired = True
            self.items_consumed += 1
 
        if not t1_fired and not t2_fired:
            self.deadlock_detected = True
 
        record = {
            "step":         self.step_count,
            "state_before": state_before,
            "t1_fired":     t1_fired,
            "t2_fired":     t2_fired,
            "state_after":  self.net.state_snapshot(),
            "deadlock":     self.deadlock_detected,
        }
        self.history.append(record)
 
        # store for draw()
        self._last_t1 = t1_fired
        self._last_t2 = t2_fired
        return record
 
    def run_simulation(self, max_steps: int = 20) -> None:
        """Plain console simulation (no graphics)."""
        self._print_header(max_steps)
        for _ in range(max_steps):
            record = self.run_step()
            self._print_step(record)
            time.sleep(self.delay)
            if self.deadlock_detected:
                print("\n  ⚠  DEADLOCK — no enabled transition. Stopping.\n")
                break
        self._print_statistics()
 
    def get_statistics(self) -> dict:
        final = self.net.state_snapshot()
        return {
            "Total steps run":           self.step_count,
            "Items produced (T1)":       self.items_produced,
            "Items consumed (T2)":       self.items_consumed,
            "Items in buffer (P2)":      final["P2"],
            "Items consumed total (P3)": final["P3"],
            "Resources remaining (P1)":  final["P1"],
            "Deadlock occurred":         self.deadlock_detected,
        }
 
    def get_history(self) -> list:
        return self.history
 
    # ── Console helpers ───────────────────────────────────────────────────────
 
    def _print_header(self, max_steps):
        print("=" * 55)
        print("   PETRI NET SIMULATION — Producer-Consumer System")
        print("=" * 55)
        print(f"   Initial state : {self.net}")
        print(f"   Max steps     : {max_steps}")
        print(f"   Step delay    : {self.delay}s")
        print("=" * 55)
 
    def _print_step(self, record: dict):
        sb, sa = record["state_before"], record["state_after"]
        fired = []
        if record["t1_fired"]: fired.append("T1(produce)")
        if record["t2_fired"]: fired.append("T2(consume)")
        fired_str = ", ".join(fired) if fired else "NONE (deadlock)"
        print(f"  Step {record['step']:>3} │ "
              f"P1:{sb['P1']}→{sa['P1']}  "
              f"P2:{sb['P2']}→{sa['P2']}  "
              f"P3:{sb['P3']}→{sa['P3']}  │ "
              f"Fired: {fired_str}")
 
    def _print_statistics(self):
        print("\n" + "=" * 55)
        print("   SIMULATION RESULTS")
        print("=" * 55)
        for k, v in self.get_statistics().items():
            print(f"   {k:<30}: {v}")
        print("=" * 55)
 
    # ══════════════════════════════════════════════════════════════════════════
    # VISUALIZATION
    # ══════════════════════════════════════════════════════════════════════════
 
    def draw(self):
        """
        Create (first call) or refresh (subsequent calls) the matplotlib figure.
 
        Layout
        ──────
        Left panel  (ax):      Petri net graph
        Right panel (ax_log):  Step log / statistics
        """
        if self._fig is None:
            self._build_figure()
 
        self._ax.cla()
        self._ax_log.cla()
 
        self._draw_net()
        self._draw_log_panel()
 
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()
 
    # ── Figure bootstrap ─────────────────────────────────────────────────────
 
    def _build_figure(self):
        plt.ion()   # interactive mode: show without blocking
        self._fig, (self._ax, self._ax_log) = plt.subplots(
            1, 2,
            figsize=(14, 6),
            gridspec_kw={"width_ratios": [2, 1]},
        )
        self._fig.patch.set_facecolor(COL["bg"])
        self._fig.suptitle(
            "Petri Net Simulation — Producer-Consumer",
            color="white", fontsize=14, fontweight="bold", y=0.97,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
 
    # ── Main net drawing ─────────────────────────────────────────────────────
 
    def _draw_net(self):
        ax = self._ax
        ax.set_facecolor(COL["bg"])
        ax.set_xlim(0, 10)
        ax.set_ylim(1.5, 8.5)
        ax.set_aspect("equal")
        ax.axis("off")
 
        # title row
        ax.text(5, 8.2, "Petri Net Graph", color="white",
                ha="center", fontsize=11, fontweight="bold")
 
        # ── Buffer capacity bar ───────────────────────────────────────────
        bx, by = PLACE_POS["P2"]
        ax.text(bx, by + 1.6, f"Buffer limit = {self.net.buffer_limit}",
                ha="center", color=COL["text_dim"], fontsize=8)
        for i in range(self.net.buffer_limit):
            slot_x = bx - (self.net.buffer_limit - 1) * 0.2 + i * 0.4
            filled = i < self.net.places["P2"]
            ax.add_patch(plt.Rectangle(
                (slot_x - 0.15, by + 0.85), 0.3, 0.3,
                linewidth=1, edgecolor=COL["place_edge"],
                facecolor=COL["token"] if filled else "#1e293b",
                zorder=3,
            ))
 
        # ── Arcs ──────────────────────────────────────────────────────────
        for src, dst in ARCS:
            self._draw_arc(ax, src, dst)
 
        # ── Transitions ───────────────────────────────────────────────────
        for tname, (tx, ty) in TRANS_POS.items():
            fired = (tname == "T1" and self._last_t1) or \
                    (tname == "T2" and self._last_t2)
            dead  = self.deadlock_detected
            self._draw_transition(ax, tname, tx, ty, fired, dead)
 
        # ── Places ────────────────────────────────────────────────────────
        for pname, (px, py) in PLACE_POS.items():
            tokens = self.net.places[pname]
            self._draw_place(ax, pname, px, py, tokens)
 
        # ── Step counter ──────────────────────────────────────────────────
        status = "⚠ DEADLOCK" if self.deadlock_detected else f"Step {self.step_count}"
        col    = COL["dead_text"] if self.deadlock_detected else COL["ok_text"]
        ax.text(5, 2.0, status, ha="center", color=col,
                fontsize=12, fontweight="bold")
 
        # ── Fired label ───────────────────────────────────────────────────
        if self.step_count > 0:
            fired_parts = []
            if self._last_t1: fired_parts.append("T1 (produce)")
            if self._last_t2: fired_parts.append("T2 (consume)")
            label = "Fired: " + " + ".join(fired_parts) if fired_parts else "Fired: NONE"
            ax.text(5, 1.65, label, ha="center",
                    color=COL["trans_fire"] if fired_parts else COL["dead_text"],
                    fontsize=9)
 
    # ── Place drawing ─────────────────────────────────────────────────────────
 
    def _draw_place(self, ax, name: str, cx: float, cy: float, tokens: int):
        # outer ring
        ring = Circle((cx, cy), PLACE_RADIUS + 0.06,
                       color=COL["place_edge"], zorder=3)
        ax.add_patch(ring)
        # filled circle
        circle = Circle((cx, cy), PLACE_RADIUS,
                         color=COL["place_face"], zorder=4)
        ax.add_patch(circle)
 
        # token display
        if tokens <= MAX_TOKENS_DOTS:
            self._draw_token_dots(ax, cx, cy, tokens)
        else:
            ax.text(cx, cy + 0.05, str(tokens),
                    ha="center", va="center",
                    color=COL["token"], fontsize=12, fontweight="bold", zorder=6)
 
        # place name label (above circle)
        ax.text(cx, cy + PLACE_RADIUS + 0.28, name,
                ha="center", va="bottom",
                color="white", fontsize=11, fontweight="bold", zorder=5)
 
        # description label (below circle)
        desc = {"P1": "Resources", "P2": "Buffer", "P3": "Consumed"}[name]
        ax.text(cx, cy - PLACE_RADIUS - 0.22, f"{desc}\n({tokens} token{'s' if tokens != 1 else ''})",
                ha="center", va="top",
                color=COL["text_dim"], fontsize=7.5, zorder=5)
 
    def _draw_token_dots(self, ax, cx: float, cy: float, n: int):
        """Draw n dots arranged in a neat pattern inside a place."""
        positions = {
            0: [],
            1: [(0, 0)],
            2: [(-0.15, 0), (0.15, 0)],
            3: [(0, 0.17), (-0.17, -0.1), (0.17, -0.1)],
            4: [(-0.15, 0.15), (0.15, 0.15), (-0.15, -0.15), (0.15, -0.15)],
            5: [(0, 0.18), (-0.17, 0.06), (0.17, 0.06), (-0.13, -0.16), (0.13, -0.16)],
        }
        for dx, dy in positions.get(n, []):
            dot = Circle((cx + dx, cy + dy), 0.08,
                         color=COL["token"], zorder=6)
            ax.add_patch(dot)
 
    # ── Transition drawing ────────────────────────────────────────────────────
 
    def _draw_transition(self, ax, name: str, tx: float, ty: float,
                         fired: bool, dead: bool):
        if dead and not fired:
            face_col = COL["trans_dead"]
            edge_col = COL["dead_text"]
        elif fired:
            face_col = COL["trans_fire"]
            edge_col = COL["trans_fire"]
        else:
            face_col = COL["trans_idle"]
            edge_col = COL["trans_edge"]
 
        # glow effect when firing
        if fired:
            glow = FancyBboxPatch(
                (tx - TRANS_W - 0.1, ty - TRANS_H - 0.1),
                (TRANS_W + 0.1) * 2, (TRANS_H + 0.1) * 2,
                boxstyle="round,pad=0.05",
                facecolor=COL["trans_fire"], alpha=0.25,
                edgecolor="none", zorder=2,
            )
            ax.add_patch(glow)
 
        rect = FancyBboxPatch(
            (tx - TRANS_W, ty - TRANS_H),
            TRANS_W * 2, TRANS_H * 2,
            boxstyle="round,pad=0.05",
            facecolor=face_col,
            edgecolor=edge_col, linewidth=2,
            zorder=3,
        )
        ax.add_patch(rect)
 
        ax.text(tx, ty + 0.15, name,
                ha="center", va="center",
                color="white", fontsize=12, fontweight="bold", zorder=4)
 
        desc = "Produce" if name == "T1" else "Consume"
        ax.text(tx, ty - 0.22, desc,
                ha="center", va="center",
                color="white", fontsize=7.5, zorder=4)
 
        # enabling condition below rectangle
        guard = "P1>0 ∧ P2<3" if name == "T1" else "P2>0"
        ax.text(tx, ty - TRANS_H - 0.22, guard,
                ha="center", va="top",
                color=COL["text_dim"], fontsize=7, zorder=4)
 
    # ── Arc drawing ───────────────────────────────────────────────────────────
 
    def _draw_arc(self, ax, src: str, dst: str):
        """Draw an arc from src to dst, accounting for circle / rect boundaries."""
        sx, sy = self._node_centre(src)
        dx, dy = self._node_centre(dst)
 
        # compute edge points (so arrow starts/ends at shape boundary)
        sx2, sy2 = self._edge_point(src, dx, dy)
        dx2, dy2 = self._edge_point(dst, sx, sy)
 
        # pick colour: active if the corresponding transition fired
        active = self._arc_is_active(src, dst)
        col = COL["arc_active"] if active else COL["arc"]
        lw  = 2.0 if active else 1.2
        alpha = 1.0 if active else 0.5
 
        ax.annotate(
            "", xy=(dx2, dy2), xytext=(sx2, sy2),
            arrowprops=dict(
                arrowstyle="-|>",
                color=col,
                lw=lw,
                mutation_scale=14,
                alpha=alpha,
            ),
            zorder=2,
        )
 
    def _node_centre(self, name: str):
        if name in PLACE_POS:
            return PLACE_POS[name]
        return TRANS_POS[name]
 
    def _edge_point(self, name: str, toward_x: float, toward_y: float):
        """Return the point on the boundary of shape 'name' facing toward_x/y."""
        cx, cy = self._node_centre(name)
        dx, dy = toward_x - cx, toward_y - cy
        dist = math.hypot(dx, dy)
        if dist == 0:
            return cx, cy
        ux, uy = dx / dist, dy / dist   # unit vector
 
        if name in PLACE_POS:
            r = PLACE_RADIUS + 0.06     # slightly outside ring
            return cx + ux * r, cy + uy * r
 
        # Transition: find intersection with rectangle boundary
        # Use parametric line: P = (cx,cy) + t*(ux,uy)
        # Clip by half-widths
        if ux == 0:
            t = TRANS_H / abs(uy)
        elif uy == 0:
            t = TRANS_W / abs(ux)
        else:
            t = min(TRANS_W / abs(ux), TRANS_H / abs(uy))
        return cx + ux * t, cy + uy * t
 
    def _arc_is_active(self, src: str, dst: str) -> bool:
        """An arc lights up when its associated transition fired this step."""
        if src == "P1" and dst == "T1": return self._last_t1
        if src == "T1" and dst == "P2": return self._last_t1
        if src == "P2" and dst == "T2": return self._last_t2
        if src == "T2" and dst == "P3": return self._last_t2
        return False
 
    # ── Log / stats panel ────────────────────────────────────────────────────
 
    def _draw_log_panel(self):
        ax = self._ax_log
        ax.set_facecolor(COL["panel_bg"])
        ax.axis("off")
 
        # Title
        ax.text(0.5, 0.97, "Simulation Log", transform=ax.transAxes,
                ha="center", va="top", color="white",
                fontsize=10, fontweight="bold")
 
        # Build log lines from history (last 12 lines)
        lines = []
        for rec in self.history:
            sb, sa = rec["state_before"], rec["state_after"]
            fired = []
            if rec["t1_fired"]: fired.append("T1")
            if rec["t2_fired"]: fired.append("T2")
            fs = "+".join(fired) if fired else "DEAD"
            colour = COL["ok_text"] if fired else COL["dead_text"]
            lines.append((
                f"#{rec['step']:>2}  "
                f"P1:{sa['P1']}  P2:{sa['P2']}  P3:{sa['P3']}  "
                f"[{fs}]",
                colour
            ))
 
        # show last 12
        visible = lines[-12:]
        y = 0.90
        for text, col in visible:
            ax.text(0.04, y, text, transform=ax.transAxes,
                    color=col, fontsize=7.5,
                    fontfamily="monospace", va="top")
            y -= 0.065
 
        # Separator
        ax.plot([0, 1], [0.07, 0.07], color=COL["arc"], linewidth=0.5,
                transform=ax.transAxes, alpha=0.5)
 
        # Stats block
        stats = self.get_statistics()
        stat_lines = [
            f"Produced : {stats['Items produced (T1)']}",
            f"Consumed : {stats['Items consumed (T2)']}",
            f"Buffer   : {stats['Items in buffer (P2)']}",
            f"Steps    : {stats['Total steps run']}",
        ]
        sy = 0.055
        for sl in reversed(stat_lines):
            ax.text(0.5, sy, sl, transform=ax.transAxes,
                    ha="center", color=COL["text_dim"], fontsize=8,
                    fontfamily="monospace")
            sy -= 0.05
 
        if self.deadlock_detected:
            ax.text(0.5, 0.005, "⚠ DEADLOCK DETECTED",
                    transform=ax.transAxes,
                    ha="center", color=COL["dead_text"],
                    fontsize=9, fontweight="bold")
 
    # ══════════════════════════════════════════════════════════════════════════
    # run_with_visualization — main entry point
    # ══════════════════════════════════════════════════════════════════════════
 
    def run_with_visualization(self, max_steps: int = 20):
        """
        Run the simulation with a live matplotlib window.
 
        The initial state is drawn before the first step so you can see
        the starting tokens. After each step the display refreshes and
        the console prints the step record.
        """
        self._print_header(max_steps)
 
        # Draw initial state (step 0)
        self.draw()
        plt.pause(self.delay)
 
        for _ in range(max_steps):
            record = self.run_step()
            self._print_step(record)
 
            self.draw()
            plt.pause(self.delay)
 
            if self.deadlock_detected:
                print("\n  ⚠  DEADLOCK — no enabled transition. Stopping.\n")
                break
 
        self._print_statistics()
 
        # Keep window open after simulation ends
        plt.ioff()
        print("\n  [Close the matplotlib window to exit]")
        plt.show()
 
 
# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
 
if __name__ == "__main__":
    net = PetriNet(p1=5, p2=0, p3=0, buffer_limit=3)
    sim = Simulation(net, delay=1.0)
 
    # Run with live visualization
    sim.run_with_visualization(max_steps=15)