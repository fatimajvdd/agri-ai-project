"""Draws docs/architecture.png (run: python docs/make_architecture_diagram.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(12, 6.4)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 6.4)


def box(x, y, w, h, text, fc, ec="#1b5e20", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fc, ec=ec, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, label="", dy=0.12):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#37474f", lw=1.4))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, fontsize=7.5, ha="center", color="#37474f")


D, A, U = "#fff8e1", "#c8e6c9", "#e3f2fd"
box(0.2, 4.9, 2.6, 1.1, "File 1: Historical crop data\n(district x year x crop)", D)
box(0.2, 3.3, 2.6, 1.1, "File 2: Soil & environment\n(district context)", D)
box(0.2, 1.7, 2.6, 1.1, "File 3: Knowledge base\n(124 entries)", D)
box(3.6, 5.1, 2.7, 1.0, "Farmer inputs (runtime form)\nland, crops, min/max, rotation", U)
box(3.6, 3.0, 2.7, 1.5, "Preprocessing\nPunjab filter, name cleaning,\noutlier flags, district level", "#eceff1", fs=9)
box(3.6, 0.9, 2.7, 1.5, "ALGORITHM 1\nPropositional Logic\n(forward chaining over\nKB-derived Horn clauses)", A, bold=True)
box(9.6, 4.4, 2.2, 1.3, "Reference yields,\narea shares,\nperformance index", "#eceff1")
box(6.9, 2.3, 2.3, 1.5, "ALGORITHM 2\nCSP\n(backtracking + forward\nchecking)", A, bold=True)
box(9.6, 2.3, 2.2, 1.5, "ALGORITHM 3\nGenetic Algorithm\n(fitness, selection,\ncrossover, mutation)", A, bold=True)
box(9.6, 0.3, 2.2, 1.3, "Validated plan +\nexplanations + charts\n(Streamlit)", U, bold=True)
box(6.9, 0.3, 2.3, 1.3, "Advisor page +\nguidance for planned\ncrops", U)
arrow(2.8, 5.4, 3.6, 4.2); arrow(2.8, 3.85, 3.6, 3.7); arrow(2.8, 2.25, 3.6, 1.8)
arrow(6.3, 4.2, 9.6, 4.9, "historical yields")
arrow(6.3, 1.9, 6.9, 2.7, "belt rule /\nwater rule", dy=-0.45)
arrow(6.3, 5.4, 7.6, 3.8, "land, limits,\nrotation")
arrow(9.2, 3.05, 9.6, 3.05, "feasible\nseeds")
arrow(9.6, 2.7, 9.2, 2.7)
arrow(10.7, 2.3, 10.7, 1.6, "best plan")
arrow(8.05, 2.3, 9.6, 1.4, "CSP validates\nfinal plan", dy=-0.35)
arrow(5.0, 0.9, 6.9, 0.9, "KB answers")
arrow(10.7, 4.4, 10.7, 3.8, "fitness inputs")
ax.set_title("System architecture: one pipeline, three AI algorithms", fontsize=13, fontweight="bold")
fig.tight_layout(); fig.savefig("docs/architecture.png", dpi=160)
