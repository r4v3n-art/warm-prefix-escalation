"""Generate publication-ready E2 v2 figures from validated summary JSON."""
from pathlib import Path

from analysis.e2_v2 import ARMS

LABELS = ("Direct 32B", "Direct 32B + repair", "Hybrid traceback", "Warm raw")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#6A3D9A")
MARKERS = ("o", "s", "D", "^")
STYLES = ("solid", "dashed", "dashdot", "dotted")


def _save(fig, folder, name):
    paths = []
    for suffix in ("pdf", "png"):
        path = folder / f"{name}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white",
                    metadata={"Creator": "Paper 3 E2 v2 analysis"})
        paths.append(path)
    return paths


def figures(summary, folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ImportError as exc:
        raise RuntimeError("Figure generation requires: pip install -r analysis/requirements.txt") from exc
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelweight": "normal",
                         "pdf.fonttype": 42, "savefig.dpi": 300})
    paths = []
    for c, group in summary["groups"].items():
        arms = group["arms"]
        n = arms[ARMS[0]]["n_task_seeds"]
        suffix = f" | concurrency {c}"
        if summary["dry_run"]:
            suffix += "\nSCRIPTED SMOKE (not data)"

        fig, ax = plt.subplots(figsize=(6.5, 4.25), layout="constrained")
        for arm, label, color, marker in zip(ARMS, LABELS, COLORS, MARKERS):
            metrics = arms[arm]["cluster_bootstrap"]
            x, y = metrics["32b_active_s"], metrics["hidden_solve_rate"]
            ax.scatter([x["mean"]], [y["mean"]], marker=marker, color=color, label=label, s=55, zorder=3)
            ax.hlines(y["mean"], *x["ci95"], color=color, alpha=0.8, linewidth=1.3)
            ax.vlines(x["mean"], *y["ci95"], color=color, alpha=0.8, linewidth=1.3)
        ax.set(title="Large-tier work vs. hidden-test accuracy" + suffix,
               xlabel="Mean active 32B seconds per trial", ylabel="Trials solving all 10 hidden tests",
               ylim=(-0.03, 1.03))
        ax.xaxis.set_label_coords(0.5, -0.085)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", linestyle=":", color="#D7DBE1")
        ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.08))
        fig.supxlabel(f"N = {n} trials per arm; bars: task-cluster bootstrap 95% intervals", fontsize=8)
        paths.extend(_save(fig, folder, f"e2-v2-pareto-c{c}"))
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 4.25), layout="constrained")
        for arm, label, color, style in zip(ARMS, LABELS, COLORS, STYLES):
            values = arms[arm]["latencies_s"]
            # Ties are drawn at the same x, yielding a right-continuous empirical CDF.
            ranks = list(range(1, len(values) + 1))
            last_x = max(a["latencies_s"][-1] for a in arms.values())
            ax.step([0, *values, last_x], [0, *(i / len(values) for i in ranks), 1],
                    where="post", label=label, color=color, linestyle=style, linewidth=1.8)
        ax.set(title="End-to-end latency distribution" + suffix, xlabel="Wall-clock seconds",
               ylabel="Fraction of trials completed", xlim=(0, None), ylim=(0, 1.03))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", linestyle=":", color="#D7DBE1")
        ax.legend(frameon=False, loc="lower right")
        fig.supxlabel(f"N = {n} trials per arm, including non-solves", fontsize=8)
        paths.extend(_save(fig, folder, f"e2-v2-latency-cdf-c{c}"))
        plt.close(fig)
    return paths
