"""Draw report Figures 1 and 2 from the aggregate tables written by stage 06."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTPUTS = Path(__file__).resolve().parent / "outputs"
RF, GB = "Random forest", "LightGBM"
BLUE, ORANGE, RED = "#285c8f", "#ca520d", "#ae1616"


def save(fig, filename):
    path = OUTPUTS / "figures" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {path.name}")


def plot_machines(table):
    """Compare the two models with random selection at each machine's quota."""
    columns = ["Held-out machine", "N", "NG", "Reviewed K"]
    data = table.pivot(index=columns, columns="Model", values="NG caught").reset_index()
    if data[[RF, GB]].isna().any().any() or data["Held-out machine"].duplicated().any():
        raise ValueError("Both models must use the same machine queues and quotas.")
    if not (data["Reviewed K"] == data["N"] // 10).all():
        raise ValueError("Expected the per-machine 10% cap from stage 06.")

    expected = data["Reviewed K"] * data["NG"] / data["N"]
    x = np.arange(len(data))
    width = 0.27
    fig, ax = plt.subplots(figsize=(5.4, 2.95))
    ax.bar(x - width, expected, width, color="#dedede", edgecolor="#505050",
           linewidth=0.6, hatch="///", label="Random exp.")
    for offset, model, color, hatch in [(0, RF, BLUE, ""), (width, GB, ORANGE, "..")]:
        bars = ax.bar(x + offset, data[model], width, label=model, color=color,
                      edgecolor="#33271e", hatch=hatch, linewidth=0.35)
        ax.bar_label(bars, padding=1.5, fontsize=9.5, color=color, fontweight="bold")

    # Only flag the observed shortfall when both counts fall below the expectation.
    if data.loc[0, "Held-out machine"] == "Machine 1" and max(data.loc[0, [RF, GB]]) < expected[0]:
        ax.annotate("Below random\nexpectation", xy=(x[0], expected[0]),
                    xytext=(0.22, 0.62), textcoords="axes fraction", ha="center",
                    color=RED, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.8),
                    arrowprops=dict(arrowstyle="->", color=RED, lw=1))

    labels = [f"{name.replace('Machine ', 'M')}\n({k}/{ng})"
              for name, k, ng in zip(data["Held-out machine"], data["Reviewed K"], data["NG"])]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.14 * max(expected.max(), data[[RF, GB]].max().max()))
    ax.set_xlabel("Held-out machine (K slots / total NG)")
    ax.set_ylabel("NG records prioritised")
    ax.grid(axis="y", linestyle="--", linewidth=0.55, color="#ced2d6")
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, handlelength=1.5)
    save(fig, "qc_figure_1_machine.png")


def plot_budgets(table):
    """Show matches and pooled recall using the same denominator for both axes."""
    totals = (table["NG caught"] + table["NG not prioritised"]).unique()
    if len(totals) != 1 or totals[0] <= 0:
        raise ValueError("Expected a single positive NG total across budgets.")
    total_ng = int(totals[0])
    if not (table["NG caught"] + table["Other records reviewed"] == table["Reviewed K"]).all():
        raise ValueError("Review counts do not add up to K.")

    keys = ["Reviewed K", "Offline budget (%)", "Random expected NG caught"]
    levels = table[keys].drop_duplicates().sort_values("Reviewed K")
    hits = table.pivot(index="Reviewed K", columns="Method", values="NG caught")
    k = levels["Reviewed K"].to_numpy()
    if levels["Reviewed K"].duplicated().any() or hits.isna().any().any():
        raise ValueError("Expected matching budgets and random expectations across methods.")

    fig, ax = plt.subplots(figsize=(5.4, 3.05))
    styles = [
        (GB, ORANGE, "o", "-"), (RF, BLUE, "s", "--"),
        ("Shallow NG tree", "#247836", "^", "-."), ("Ridge", "#732696", "D", ":"),
    ]
    for method, color, marker, line in styles:
        ax.plot(k, hits.loc[k, method], label=method, color=color, linestyle=line,
                marker=marker, markersize=5.5, linewidth=1.9)
    ax.plot(k, levels["Random expected NG caught"], label="Random exp.",
            color="#737373", linestyle="--", linewidth=1.3)

    # The illustrative gate is 50% recall at the principal 10% review budget.
    gate = int(np.ceil(total_ng / 2))
    main_k = int(levels.loc[levels["Offline budget (%)"] == 10, "Reviewed K"].item())
    caught = int(hits.at[main_k, GB])
    ax.axhline(gate, color="#353535", linewidth=1, linestyle="-.", zorder=0)
    ax.text(k.min(), gate + 0.02 * total_ng, f"Illustrative 50% gate ({gate} NG)", fontsize=9.5)
    ax.annotate(f"{caught} NG\n({caught - gate:+d} vs gate)", xy=(main_k, caught),
                xytext=(-10, 5), textcoords="offset points", ha="right", va="bottom",
                fontsize=9, color=RED, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1))
    ax.set_xticks(k, [f"{slots}\n({pct:g}%)" for slots, pct in zip(k, levels["Offline budget (%)"])])
    ax.set_ylim(0, max(0.60 * total_ng, 1.08 * hits.max().max()))
    ax.set_xlabel("Review budget K (share of all records)")
    ax.set_ylabel(f"NG records prioritised (of {total_ng})")
    ax.grid(axis="y", linestyle="--", linewidth=0.55, color="#ced2d6")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.5,
              frameon=False, handlelength=1.8, columnspacing=1.2, handletextpad=0.4)
    right = ax.secondary_yaxis("right", functions=(
        lambda y: y * 100 / total_ng, lambda pct: pct * total_ng / 100
    ))
    right.spines["right"].set_visible(True)
    right.set_ylabel("NG recall (%)")
    save(fig, "qc_figure_2_budget.png")


if __name__ == "__main__":
    tables = OUTPUTS / "tables"
    machine_file = tables / "qc_heldout_machine_budget.csv"
    budget_file = tables / "qc_matched_inspection_budget.csv"
    if not machine_file.is_file() or not budget_file.is_file():
        raise SystemExit("Missing stage 06 tables. Run python run_all.py --data path/to/Etch.csv first.")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.85, "hatch.linewidth": 0.6,
    })
    plot_machines(pd.read_csv(machine_file))
    plot_budgets(pd.read_csv(budget_file))
