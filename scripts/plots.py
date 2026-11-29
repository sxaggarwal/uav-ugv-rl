"""Make all report figures and summary tables from results/runs and results/eval.

    uv run scripts/plots.py
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uavugv.config import DIFFICULTY, make_config

# Fixed colour per entity (categorical order of the reference palette);
# baselines are neutral reference lines.
COLORS = {
    "PPO-basic": "#257de0", "PPO-rich": "#f47230", "DQN-basic": "#00b894", "DQN-rich": "#f2a600",
    "Frontier": "#191919", "Random": "#9c9c9c",
}
STYLE = {"Frontier": "--", "Random": ":"}
TEAM_COLORS = {"none": "#257de0", "blind": "#f47230", "aware": "#00b894"}
TEAM_LABEL = {"none": "UAV only", "blind": "+UGV (unobserved)", "aware": "+UGV (observed)"}
DIFF_ORDER = list(DIFFICULTY)
TEXT2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXT2, "axes.labelcolor": "#191919", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2,
})


def label(row) -> str:
    if row["method"] in ("frontier", "random"):
        return row["method"].capitalize()
    return f"{row['algo'].upper()}-{row['obs']}"


def bar(ax, names, values, errs, colors, fmt="{:.2f}"):
    x = np.arange(len(names))
    ax.bar(x, values, yerr=errs, color=colors, width=0.7, edgecolor="white", linewidth=2,
           error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.grid(axis="x", visible=False)
    for xi, v, e in zip(x, values, errs):
        ax.annotate(fmt.format(v), (xi, v + e), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7, color="#191919")


# ---------------------------------------------------------------- data
def load_episodes(eval_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(eval_dir / "episodes.csv")
    df["label"] = df.apply(label, axis=1)
    limits = {d: make_config(d).episode_limit for d in DIFF_ORDER}
    for k in ("steps_to_80", "steps_to_95"):  # never reached -> censored at episode limit
        df[k] = np.where(df[k] < 0, df.eval_difficulty.map(limits), df[k])
    return df


def per_seed(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean over episodes per training seed, then mean/std across seeds."""
    s = df.groupby(keys + ["train_seed"])[metrics].mean().reset_index()
    return s.groupby(keys)[metrics].agg(["mean", "std"]).fillna(0.0)


def learning_curve(run_dir: str, grid: np.ndarray, window: int = 50) -> np.ndarray:
    files = glob.glob(f"{run_dir}/monitor/*.csv")
    m = pd.concat(pd.read_csv(f, skiprows=1) for f in files).sort_values("t")
    steps = m.l.cumsum().to_numpy()
    r = m.r.rolling(window, min_periods=1).mean().to_numpy()
    return np.interp(grid, steps, r)


# ---------------------------------------------------------------- figures
def fig_learning(runs: Path, out: Path):
    groups = {"Exp 1-2 (UAV only)": [("PPO-basic", "medium_basic_none_ppo"), ("PPO-rich", "medium_rich_none_ppo"),
                                     ("DQN-basic", "medium_basic_none_dqn"), ("DQN-rich", "medium_rich_none_dqn")]}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    grid = np.linspace(5_000, 300_000, 120)
    for name, prefix in groups["Exp 1-2 (UAV only)"]:
        dirs = sorted(glob.glob(str(runs / f"{prefix}_s*")))
        if not dirs:
            continue
        ys = np.stack([learning_curve(d, grid) for d in dirs])
        mu, sd = ys.mean(0), ys.std(0)
        ax.plot(grid, mu, color=COLORS[name], label=name)
        ax.fill_between(grid, mu - sd, mu + sd, color=COLORS[name], alpha=0.15, lw=0)
        ax.annotate(name, (grid[-1], mu[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#191919")
    ax.set(xlabel="Training steps", ylabel="Episode reward (rolling mean)",
           title="Training reward vs steps (medium, UAV only; mean ± std over seeds)")
    ax.legend(loc="lower right")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    fig.tight_layout()
    fig.savefig(out / "fig1_learning_curves.png")
    plt.close(fig)


def fig_coverage(eval_dir: Path, out: Path):
    curves = np.load(eval_dir / "curves.npz")
    series = {"Random": ["random_none@medium"], "Frontier": ["frontier_none@medium"]}
    for name, prefix in [("PPO-basic", "medium_basic_none_ppo"), ("PPO-rich", "medium_rich_none_ppo"),
                         ("DQN-basic", "medium_basic_none_dqn"), ("DQN-rich", "medium_rich_none_dqn")]:
        series[name] = [k for k in curves.files if k.startswith(prefix) and k.endswith("@medium")]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name, keys in series.items():
        if not keys:
            continue
        y = np.mean([curves[k] for k in keys], axis=0) * 100
        ax.plot(np.arange(len(y)), y, color=COLORS[name], ls=STYLE.get(name, "-"), label=name)
    ax.axhline(95, color=TEXT2, lw=0.8)
    ax.annotate("goal 95%", (0, 95), xytext=(2, 3), textcoords="offset points", fontsize=7, color=TEXT2)
    ax.set(xlabel="Step", ylabel="Coverage (%)", ylim=(0, 100),
           title="Coverage vs time (medium, UAV only; 100 eval maps)")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig2_coverage_vs_time.png")
    plt.close(fig)


def fig_obs(df: pd.DataFrame, out: Path):
    d = df[(df.eval_difficulty == "medium") & (df.team == "none")
           & ((df.train_difficulty == "medium") | (df.train_difficulty == "-"))]
    metrics = [("coverage", "Final coverage", "{:.2f}"), ("success", "Success rate", "{:.2f}"),
               ("steps_to_80", "Steps to 80% coverage", "{:.0f}"), ("redundant_steps", "Redundant steps", "{:.0f}")]
    agg = per_seed(d, ["label"], [m for m, *_ in metrics])
    order = [n for n in COLORS if n in agg.index]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3))
    for ax, (m, title, fmt) in zip(axes, metrics):
        bar(ax, order, agg.loc[order, (m, "mean")], agg.loc[order, (m, "std")], [COLORS[n] for n in order], fmt)
        ax.set_title(title)
    fig.suptitle("Exp 1-2: algorithm and observation representation (medium, UAV only; error bars = std over seeds)")
    fig.tight_layout()
    fig.savefig(out / "fig3_observation_comparison.png")
    plt.close(fig)


def fig_team(df: pd.DataFrame, best: str, out: Path):
    groups = [best, "Frontier", "Random"]
    d = df[(df.eval_difficulty == "medium") & (df.train_difficulty.isin(["medium", "-"]))
           & df.label.isin(groups)]
    metrics = [("steps_to_95", "Steps to 95% coverage", "{:.0f}"), ("redundant_steps", "Redundant UAV steps", "{:.0f}"),
               ("success", "Success rate", "{:.2f}")]
    agg = per_seed(d, ["label", "team"], [m for m, *_ in metrics])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (m, title, fmt) in zip(axes, metrics):
        width = 0.26
        for i, team in enumerate(["none", "blind", "aware"]):
            names = [n for n in groups if (n, team) in agg.index]
            x = np.array([groups.index(n) for n in names]) + (i - 1) * width
            v = [agg.loc[(n, team), (m, "mean")] for n in names]
            e = [agg.loc[(n, team), (m, "std")] for n in names]
            ax.bar(x, v, width, yerr=e, color=TEAM_COLORS[team], label=TEAM_LABEL[team],
                   edgecolor="white", linewidth=2, error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
            for xi, vi, ei in zip(x, v, e):
                ax.annotate(fmt.format(vi), (xi, vi + ei), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=6.5)
        ax.set_xticks(range(len(groups)), [f"{g} UAV" if g == "Random" else g for g in groups])
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0))
    fig.suptitle("Exp 3: effect of the UGV teammate and of observing it (medium; Random UAV shows the UGV's own contribution)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig4_ugv_information.png")
    plt.close(fig)


def fig_difficulty(df: pd.DataFrame, best: str, out: Path):
    d = df[df.team == "none"]
    rl = d[d.label == best]
    series = {
        f"{best} (trained per level)": rl[rl.train_difficulty == rl.eval_difficulty],
        f"{best} (trained on medium, zero-shot)": rl[rl.train_difficulty == "medium"],
        "Frontier": d[d.label == "Frontier"],
        "Random": d[d.label == "Random"],
    }
    colors = [COLORS[best], "#6a4ce2", COLORS["Frontier"], COLORS["Random"]]
    styles = ["-", "-", "--", ":"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, (m, title) in zip(axes, [("success", "Success rate"), ("coverage", "Final coverage"),
                                     ("collisions", "Collisions / episode")]):
        for (name, sub), c, ls in zip(series.items(), colors, styles):
            if sub.empty:
                continue
            agg = per_seed(sub, ["eval_difficulty"], [m]).reindex(DIFF_ORDER)
            ax.errorbar(range(3), agg[(m, "mean")], yerr=agg[(m, "std")], color=c, ls=ls, marker="o",
                        ms=5, capsize=2, label=name)
        ax.set_xticks(range(3), DIFF_ORDER)
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0))
    fig.suptitle("Exp 4: performance vs environment difficulty (UAV only)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig5_difficulty.png")
    plt.close(fig)


def tables(df: pd.DataFrame, out: Path):
    metrics = ["coverage", "success", "steps", "steps_to_80", "steps_to_95", "collisions",
               "redundant_steps", "revisits", "distance", "return"]
    same = df[(df.train_difficulty == df.eval_difficulty) | (df.train_difficulty == "-")]
    agg = per_seed(same, ["eval_difficulty", "team", "label"], metrics)
    flat = pd.DataFrame({m: agg[(m, "mean")].map("{:.2f}".format) + " ± " + agg[(m, "std")].map("{:.2f}".format)
                         for m in metrics})
    (out / "summary.md").write_text(flat.reset_index().to_markdown(index=False))
    zs = df[(df.team == "none") & (df.train_difficulty == "medium")]
    if not zs.empty:
        z = per_seed(zs, ["label", "eval_difficulty"], ["coverage", "success", "collisions"])
        z.columns = [f"{m} {stat}" for m, stat in z.columns]
        z = z.reset_index().rename(columns={"label": "policy (trained on medium)", "eval_difficulty": "evaluated on"})
        (out / "zero_shot.md").write_text(z.round(3).to_markdown(index=False))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("results/runs"))
    p.add_argument("--eval", type=Path, default=Path("results/eval"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--best", default="PPO-rich", help="config used for Exp 3-4")
    a = p.parse_args(argv)
    figs, tabs = a.out / "figures", a.out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)

    df = load_episodes(a.eval)
    fig_learning(a.runs, figs)
    fig_coverage(a.eval, figs)
    fig_obs(df, figs)
    fig_team(df, a.best, figs)
    fig_difficulty(df, a.best, figs)
    tables(df, tabs)
    print(f"figures -> {figs}, tables -> {tabs}")


if __name__ == "__main__":
    main()
