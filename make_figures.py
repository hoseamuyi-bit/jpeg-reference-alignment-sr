"""Draw the four publication figures from the frozen studies and a vector schematic."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
TEAL = "#08686C"
TEAL_LIGHT = "#DDEEEE"
INK = "#182832"
MUTED = "#465964"
GRID = "#DCE4E7"
SLATE = "#536D80"
PURPLE = "#703D7B"
AMBER = "#A74D28"
PALE = "#F7F9FA"
ARMS = ("jpeg_perimeter", "dct_point_perimeter", "robust_rigid", "fixed")
ARM_LABELS = ("Interval", "Point", "Rigid", "Fixed")
LEVELS = ("native", "deformed", "diameter_480", "diameter_576", "diameter_768")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "hatch.linewidth": .45,
    "mathtext.fontset": "dejavusans", "savefig.facecolor": "white",
})


def load(root, run, item):
    return json.loads((root / run / (item + ".json")).read_bytes())


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), metadata={"Creator": "Matplotlib"})
    fig.savefig(output / (name + ".svg"), metadata={"Creator": "Matplotlib"})
    plt.close(fig)


def arrow(ax, start, end, color=SLATE, style="-", scale=8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale,
                                 color=color, linewidth=1.1, linestyle=style,
                                 shrinkA=0, shrinkB=0))


def scene(ax, x, y, size, moved=False, patched=False, oracle=False):
    """Schematic architectural texture with an overlaid local displacement."""
    box = Rectangle((x, y), size, size, facecolor="#EAF3F5",
                    edgecolor=SLATE, linewidth=.55)
    ax.add_patch(box)

    def coords(points):
        return [(x + size * u, y + size * v) for u, v in points]

    def shape(points, fill):
        poly = Polygon(coords(points), closed=True, facecolor=fill,
                       edgecolor="none", clip_path=box)
        ax.add_patch(poly)

    dx = .055 if moved else 0
    shape([(-.02, .16), (1.02, .16), (1.02, -.02), (-.02, -.02)], "#D0D7C0")
    shape([(.03+dx, .15), (.03+dx, .52), (.28+dx, .76), (.55+dx, .54),
           (.55+dx, .15)], "#65919A")
    shape([(.51+dx, .15), (.51+dx, .63), (.69+dx, .63), (.69+dx, .79),
           (.9+dx, .79), (.9+dx, .15)], "#D6AF7B")
    for u in (.13, .30, .62, .76):
        for v in (.26, .43):
            bend = .045 if (moved or oracle) and v == .43 and .25 < u < .68 else 0
            shape([(u+dx+bend, v), (u+.095+dx+bend, v),
                   (u+.095+dx+bend, v+.075), (u+dx+bend, v+.075)], "#314D5A")
    if moved or oracle:
        ax.add_patch(Circle((x + size*(.48+dx), y + size*.49), size*.25,
                            fill=False, linewidth=.75, linestyle=(0,(2,2)),
                            edgecolor=AMBER))
    if patched:
        offset, block = size/16, size/8
        for row in range(7):
            for col in range(7):
                if min(row, col) == 0 or max(row, col) == 6:
                    ax.add_patch(Rectangle((x + offset + col * block,
                                            y + offset + row * block), block, block,
                                           facecolor=(*matplotlib.colors.to_rgb(TEAL), .28),
                                           edgecolor="#F7FFFF", linewidth=.34))


def workflow(output):
    fig = plt.figure(figsize=(7.16, 2.48))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 7.16), ylim=(0, 2.48), aspect="equal")
    ax.axis("off")
    for x, w, title in ((.02, 1.48, "Observed inputs"), (1.68, 1.92, "JPEG evidence"),
                        (3.8, 1.29, "Shared action"), (5.3, 1.84, "Common scoring")):
        ax.hlines(2.18, x, x+w, color=GRID, linewidth=.8)
        ax.text(x, 2.31, title, weight="bold", size=8.6, va="center")

    scene(ax, .07, 1.24, .68, patched=True)
    scene(ax, .07, .44, .68, moved=True)
    ax.text(.85, 1.66, "JPEG LR", size=8, weight="bold")
    ax.text(.85, 1.47, "128 × 128", size=7.2, color=MUTED)
    ax.text(.85, .87, "HR ref.", size=8, weight="bold")
    ax.text(.85, .68, "512 × 512", size=7.2, color=MUTED)
    arrow(ax, (1.43, 1.66), (1.63, 1.66))
    arrow(ax, (1.43, .87), (1.63, .87))

    ax.add_patch(Rectangle((1.69, .49), 1.91, 1.42, facecolor=PALE, edgecolor=GRID,
                           linewidth=.85))
    ax.text(1.83, 1.72, "Measure rim intervals", weight="bold", size=8.1)
    ax.hlines(1.49, 1.85, 3.40, color=SLATE, linewidth=.8)
    ax.add_patch(Rectangle((2.33, 1.42), .61, .14, facecolor=TEAL_LIGHT,
                           edgecolor=TEAL, linewidth=.8))
    ax.vlines(2.64, 1.45, 1.53, color=TEAL, linewidth=.9)
    ax.text(1.83, 1.16, "Project shifted HR to LR", size=8)
    ax.text(1.83, .90, "Fit and pool patch losses", size=8)
    ax.text(1.83, .65, "Check outer-tile support", size=8)

    arrow(ax, (3.57, 1.21), (3.90, 1.21), TEAL)
    scene(ax, 4.00, 1.02, .79, oracle=True)
    ax.text(4.39, .80, "One reference", ha="center", weight="bold", size=8)
    ax.text(4.39, .59, r"Move by $a$ or keep", ha="center", size=7.4, color=MUTED)

    arrow(ax, (4.85, 1.42), (5.42, 1.42), TEAL)
    ax.vlines(5.43, .65, 1.78, color=TEAL, linewidth=.9)
    for i, model in enumerate(("VOSR", "Real-ESRGAN", "SwinIR-S", "Bicubic")):
        y = 1.78 - i*.375
        arrow(ax, (5.44, y), (5.68, y), TEAL, scale=6)
        ax.add_patch(Rectangle((5.72, y-.112), 1.40, .225,
                               facecolor=PALE, edgecolor=GRID, linewidth=.8))
        ax.text(5.82, y, model, va="center", size=7.8)
    ax.text(5.73, .40, "Fixed SR outputs", size=7.4, color=MUTED)
    ax.add_patch(Rectangle((.03, .04), 7.09, .26, facecolor=TEAL_LIGHT, edgecolor="none"))
    ax.text(.15, .17, "Controlled evaluation", weight="bold", color=TEAL, va="center")
    ax.text(1.69, .17,
            r"Compare pair orders with a geometric oracle that uses $a=-g$.", va="center")
    save(fig, output, "workflow")


def panel_title(ax, label, title):
    ax.text(0, 1.10, label, transform=ax.transAxes, color=TEAL,
            weight="bold", va="bottom", size=8.5)
    ax.text(.063 if ax.get_position().width > .30 else .10, 1.10, title,
            transform=ax.transAxes, weight="bold", va="bottom", size=8.5)


def tidy(ax, grid="y"):
    for side in ("right", "top", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=GRID, alpha=.83, linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=4)


def quantization(output):
    fig = plt.figure(figsize=(3.47, 2.07))
    ax = fig.add_axes((.14, .215, .825, .61))
    tidy(ax)
    h, s = 4, 1.5
    residual = np.linspace(-10, 10, 401)
    loss = lambda width: np.logaddexp(0, (residual-width)/s) + np.logaddexp(0, (-residual-width)/s)
    ax.axvspan(-h, h, facecolor=TEAL_LIGHT, zorder=0)
    ax.axvline(0, linewidth=.7, color=SLATE, linestyle=(0,(2,2)))
    ax.plot(residual, loss(0), label="Point", color=PURPLE, linestyle=(0,(4,2)), lw=1.45)
    ax.plot(residual, loss(h), label="Interval", color=TEAL, lw=1.7)
    ax.set(xlim=(-10, 10), ylim=(0, 7.15), ylabel="Coefficient loss",
           xlabel=r"Candidate residual $d$ (DCT units)", xticks=(-8,-4,0,4,8), yticks=(0,2,4,6))
    ax.set_xticklabels((r"$-8$", r"$-h$", r"$0$", r"$h$", r"$8$"))
    ax.text(0, 3.41, "Observed JPEG bin", size=7.4, ha="center", color=TEAL,
            bbox={"boxstyle":"square,pad=.2", "facecolor":TEAL_LIGHT, "edgecolor":"none"})
    ax.annotate("", xy=(-3.87, 3.09), xytext=(3.87, 3.09),
                arrowprops={"arrowstyle":"|-|", "color":TEAL, "linewidth":.68})
    ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(.5,1.016), borderaxespad=0,
              frameon=False, fontsize=7.7, handlelength=2.4)
    save(fig, output, "quantization")


def ranking(root, output):
    fig = plt.figure(figsize=(7.16, 2.63))
    left = fig.add_axes((.145, .22, .333, .55))
    right = fig.add_axes((.635, .22, .348, .55))
    panel_title(left, "a", "Model-pair ordering errors")
    panel_title(right, "b", "Paired reversal differences")
    tidy(left, "x")
    tidy(right, "x")
    cohorts = [
        ("UGC", load(root, "ugc_jpeg_confirmation", "ranking_analysis")),
        ("CLIC", load(root, "clic_jpeg_replication", "ranking_analysis")),
    ]
    heights = (8.0, 7.12, 6.24, 5.36, 3.64, 2.76, 1.88, 1.0)
    ys = (7.5, 6.12, 3.1, 1.72)
    for i, (cohort, record) in enumerate(cohorts):
        data = record["ranking"]["deformed_shift"]["SHAFE"]
        n = data["n_model_pairs"]
        for j, arm in enumerate(ARMS):
            y = heights[i*4+j]
            events = data["actions"][arm]
            rev = events["strict_reversals"]["count"]
            tie = events["new_ties"]["count"]
            color = TEAL if j == 0 else SLATE
            left.barh(y, rev*100/n, height=.50, color=color, edgecolor="none", zorder=3)
            left.barh(y, tie*100/n, left=rev*100/n, height=.50,
                      facecolor="white", edgecolor=color, hatch="////", linewidth=.68, zorder=3)
            left.text((rev+tie)*100/n+.44, y, f"{rev} + {tie}", size=7.25,
                      va="center", color=color)
        for j, (name, label, col) in enumerate((
                ("primary_pair", "vs Rigid", TEAL), ("sampler_pair", "vs Point", PURPLE))):
            y = ys[2*i+j]
            effect = data["contrasts"][name]["strict_reversals"]
            middle = effect["estimate_pp"]
            lo, hi = effect["ci95_pp"]
            right.errorbar(middle, y, xerr=[[middle-lo],[hi-middle]], capsize=2.7,
                           marker="o" if j == 0 else "D", ms=4.7, lw=1.3,
                           mfc=col if j == 0 else "white", color=col, zorder=4)
        left.text(-.345, np.mean(heights[i*4:i*4+4]), cohort, transform=left.get_yaxis_transform(),
                  ha="left", va="center", color=INK, weight="bold", fontsize=8)
        right.text(-.425, np.mean(ys[i*2:i*2+2]), cohort, transform=right.get_yaxis_transform(),
                   ha="left", va="center", color=INK, weight="bold", fontsize=8)
    for ax in (left, right):
        ax.set_ylim(.4, 8.52)
        ax.axhline(4.50, color=GRID, lw=.7)
    left.set(xlim=(0, 22), xticks=(0, 5,10,15,20), yticks=heights,
             yticklabels=ARM_LABELS*2, xlabel="Share of all pairs (%)")
    right.axvline(0, color=SLATE, lw=.9, linestyle=(0,(3,2)))
    right.set(xlim=(-16, 1), xticks=(-15, -10, -5, 0), yticks=ys,
              yticklabels=("vs Rigid", "vs Point")*2, xlabel="Interval minus comparator (pp)")
    fig.legend(handles=[
        Rectangle((0,0),1,1, facecolor=SLATE, label="Strict reversal"),
        Rectangle((0,0),1,1, facecolor="white", edgecolor=SLATE, hatch="////", label="New tie"),
    ], loc="lower left", bbox_to_anchor=(.142, .001), ncols=2, frameon=False, fontsize=7.4)
    fig.text(.633, .043, "Negative values favor Interval", fontsize=7.4, color=MUTED)
    save(fig, output, "ranking")


def boundary(root, output):
    fig = plt.figure(figsize=(7.16, 2.40))
    axes = [fig.add_axes((x, .226, .245, .53)) for x in (.087, .399, .711)]
    data = load(root, "clic_jpeg_perimeter_boundary", "boundary_analysis")["groups"]
    groups = [data[k] for k in LEVELS]
    x = [g["shift"]["coverage"]["altered_sites"]["pooled_pct"] for g in groups]

    def rates(condition, part, method, endpoint):
        return [g[condition][part][method][endpoint]["estimate_pp"] for g in groups]

    for ax, label, title in zip(
            axes, "abc", ("Shift recovery", "False correction at zero shift", "Shifted-pair reversals")):
        panel_title(ax, label, title)
        tidy(ax)
        ax.set(xlim=(-3.5, 97), xticks=(0,25,50,75,100))
        ax.set_xlim(-3.5, 100)
        ax.axvline(x[1], lw=.7, color=SLATE, linestyle=(0,(2,3)), zorder=1)

    for ax, condition in zip(axes[:2], ("shift", "zero")):
        y = rates(condition, "geometry", ARMS[0], "executed_event")
        ax.plot(x, y, color=TEAL, lw=1.5, marker="o", ms=4.0, zorder=3)
        ax.scatter([x[-1]], [y[-1]], s=23, marker="o", color=AMBER, zorder=4)
        ax.set(ylim=(-6.3,107), yticks=(0,25,50,75,100))
        ax.annotate(f"{y[-1]:.0f}%", xy=(x[-1],y[-1]), xytext=(-5,8 if condition=="shift" else -10),
                    textcoords="offset points", ha="right", size=7.4, color=AMBER)
        for j in [1, 3]:
            ax.annotate(f"{y[j]:g}%", xy=(x[j],y[j]),
                        xytext=(-5 if j==1 else 8, 8 if condition=="shift" else -12),
                        textcoords="offset points", ha="right" if j==1 else "left", size=6.9, color=TEAL)

    ax = axes[2]
    styles = ((TEAL, "-", "o"), (SLATE, (0,(1.4,2)), "s"), (PURPLE, (0,(4,2)), "^"))
    names = ("Interval", "Rigid", "Fixed")
    for method, (col, line, mark) in zip((ARMS[0], ARMS[2], ARMS[3]), styles):
        y = rates("shift", "ranking", method, "strict_reversals")
        ax.plot(x, y, color=col, linestyle=line, marker=mark, ms=3.8, lw=1.4,
                markerfacecolor="white" if method != ARMS[0] else col)
    ax.set(ylim=(-1.6, 25.2), yticks=(0,5,10,15,20,25))
    fig.legend(handles=[Line2D([0],[0], color=col, ls=ls, marker=marker, lw=1.25,
                              ms=3.6, label=name)
                        for name,(col,ls,marker) in zip(names,styles)],
               loc="upper right", bbox_to_anchor=(.99,.988), ncols=3,
               handlelength=1.65, columnspacing=.98, frameon=False, fontsize=7.3)
    fig.text(.095, .951, "Vertical guide at the primary diameter (384 HR px)", fontsize=7.4, color=MUTED)
    fig.text(.02, .50, "Trials or pairs (%)", rotation=90, ha="center", va="center", fontsize=8)
    fig.text(.519, .059, "Affected area in the nominal perimeter (%)", ha="center", size=8)
    save(fig, output, "boundary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory with the frozen study summaries")
    parser.add_argument("--output", type=Path, default=HERE / "latex" / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    workflow(args.output)
    quantization(args.output)
    ranking(args.archive, args.output)
    boundary(args.archive, args.output)


if __name__ == "__main__":
    main()

