"""README charts from the run records (light theme, reference palette slots 1-3)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SKILL = Path(sys.argv[3]) if len(sys.argv) > 3 else None
OUT.mkdir(parents=True, exist_ok=True)
RUNS = ROOT / "runs"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#bdbdbd"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 26,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110,
})
pct = FuncFormatter(lambda v, _: f"{v:.0%}")


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=10, va="bottom")


def finish(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# 1. learning curve of the reach-only research run -----------------------------------------
ev = jl(RUNS / "20261201-140833_standard/evals.jsonl")
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for key, name, c in (("success_seen_goal", "Goal read-out", BLUE), ("success_seen_chunk", "End-to-end joints", ORANGE)):
    xs = [e["iteration"] for e in ev if e.get(key) is not None]
    ys = [e[key] for e in ev if e.get(key) is not None]
    ax.plot(xs, ys, color=c, lw=2, marker="o", ms=5, label=name, zorder=3)
ax.annotate("untrained weights\n(iteration 0): 0 %", (0, 0), (5000, 0.12), color=INK2, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=AXIS))
ax.annotate("100 % from 21.5K iterations", (21499, 1.0), (26000, 0.80), color=INK2, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=AXIS))
ax.set(ylim=(-0.03, 1.06), xlim=(-1500, 62000), xlabel="training iteration")
ax.yaxis.set_major_formatter(pct)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K"))
ax.grid(axis="y", color=GRID, lw=1)
ax.legend(loc="lower right")
ax.set_title("Reaching: success on 24 fixed evaluation scenes during training")
subtitle(ax, "run 20261201-140833_standard · 60K iterations in ~1 h · physics evaluation of each new checkpoint")
finish(fig, "chart_learning_curve_reach.png")

# 2. train-until-better: round scores across both improve runs ------------------------------
r1 = jl(RUNS / "20261201-224458_improve/rounds.jsonl")
r2 = jl(RUNS / "20261202-151456_improve/rounds.jsonl")
h1 = r1[-1]["hours"]
xs1, ys1 = [r["hours"] for r in r1], [r["score"] for r in r1]
xs2, ys2 = [h1 + r["hours"] for r in r2], [r["score"] for r in r2]
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.plot(xs1, ys1, color=BLUE, lw=2, marker="o", ms=4.5, label="run 1 (20261201-224458_improve)", zorder=3)
ax.plot(xs2, ys2, color=ORANGE, lw=2, marker="o", ms=4.5, label="run 2 (20261202-151456_improve)", zorder=3)
ax.axhline(0.9, color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(0.2, 0.905, "target 90 %", color=INK2, fontsize=10, va="bottom")
ax.axvline(h1, color=AXIS, lw=1)
ax.text(h1 + 0.15, 0.62, "run 2 starts from\nrun 1's best model", color=INK2, fontsize=10)
ax.annotate(f"{ys1[0]:.0%}", (xs1[0], ys1[0]), (6, -4), textcoords="offset points", color=INK, fontsize=10)
b1 = max(range(len(ys1)), key=lambda i: ys1[i])
ax.annotate(f"best {ys1[b1]:.1%}", (xs1[b1], ys1[b1]), (-30, 10), textcoords="offset points", color=INK, fontsize=10)
ax.annotate(f"{ys2[-1]:.1%}\ndeployed", (xs2[-1], ys2[-1]), (8, -10), textcoords="offset points", color=INK,
            fontsize=10, fontweight="bold")
ax.set(ylim=(0.25, 1.0), xlim=(0, xs2[-1] + 1.6), xlabel="hours of training")
ax.yaxis.set_major_formatter(pct)
ax.grid(axis="y", color=GRID, lw=1)
ax.legend(loc="lower right")
ax.set_title("Manipulation: round score while training until better")
subtitle(ax, "score = 0.7 × seen + 0.3 × new looks, best read-out, 96 + 48 physics episodes per round · 15K iterations per round")
finish(fig, "chart_improve_rounds.png")

# 3. final evaluation of the deployed model, by suite --------------------------------------
fin = json.load(open(RUNS / "20261202-151456_improve/status.json"))["final"]["by_control"]
suites = [("seen", "Seen instruction types"), ("unseen_phrasing", "Unseen sentence forms"),
          ("unseen_objects", "Unseen colour + object"), ("new_looks", "Unseen visual looks")]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
bh = 0.36
for j, (ctl, name, c) in enumerate((("chunk", "End-to-end joints", ORANGE), ("goal", "Goal read-out", BLUE))):
    for i, (s, _) in enumerate(suites):
        r = fin[ctl][s]
        y = i + (j - 0.5) * (bh + 0.04)
        ax.barh(y, r["success"], height=bh, color=c, label=name if i == 0 else None, zorder=3)
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=4)
        ax.text(1.01, y, f"{r['success']:.1%}", va="center", fontsize=10, color=INK)
ax.set_yticks(range(len(suites)), [f"{n}\n(n = {fin['chunk'][s]['n']})" for s, n in suites])
ax.invert_yaxis()
ax.set(xlim=(0, 1.0))
ax.xaxis.set_major_formatter(pct)
ax.grid(axis="x", color=GRID, lw=1)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax.set_title("Deployed model: final physics evaluation")
subtitle(ax, "success rate per test suite · black lines = 95 % Wilson confidence interval")
finish(fig, "chart_final_suites.png")

# 4. per-skill success (separate per-skill evaluation of the deployed model) ---------------
if SKILL:
    rows = [r for p in sorted(SKILL.glob("skill_eval_*.jsonl")) for r in jl(p)]
    fam = {"obj_arm": "Reach an object", "rel": "Reach next to an object", "loc": "Reach a table spot",
           "dual": "Two arms, two goals", "home_arm": "Go home", "pick": "Pick up", "place": "Pick and place",
           "push": "Push", "stack": "Stack", "give": "Hand over", "dual_pick": "Two-arm pick"}
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        a = agg[(r["group"], r["control"])]
        a[0] += r["success"]
        a[1] += 1
    order = [g for g in fam if (g, "chunk") in agg]
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(order) + 1.6))
    for j, (ctl, name, c) in enumerate((("chunk", "End-to-end joints", ORANGE), ("goal", "Goal read-out", BLUE))):
        for i, g in enumerate(order):
            k, n = agg[(g, ctl)]
            y = i + (j - 0.5) * 0.4
            ax.barh(y, k / n, height=0.36, color=c, label=name if i == 0 else None, zorder=3)
            ax.text(k / n + 0.01, y, f"{k}/{n}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(order)), [fam[g] for g in order])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.12))
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.xaxis.set_major_formatter(pct)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04 - 0.3 / len(order)), ncol=2)
    ax.set_title("Deployed model: success by skill")
    subtitle(ax, "same new scenes for both read-outs · labels = successes / episodes")
    finish(fig, "chart_skills.png")

