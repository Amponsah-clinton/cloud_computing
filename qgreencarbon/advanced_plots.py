from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Intentionally conservative plotting defaults.  These figures are meant to look
# like reproducible scientific-Python outputs, closely matching the visual language
# of the two upstream research codebases (plain Matplotlib, visible spines, simple
# lines/markers, light grids, no infographic styling).
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _grid(ax, axis="both"):
    ax.grid(True, axis=axis, linestyle="--", linewidth=0.5, alpha=0.35)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 300 dpi is conventional for raster journal submission; PDF/SVG preserve vectors.
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_mastroianni_reproduction(df, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3))
    markers = ["o", "s", "^"]
    colors = ["blue", "green", "red"]
    for idx, (P, g) in enumerate(df.groupby("processes")):
        s = g.groupby("reps").agg(p=("p_opt", "mean"), sd=("p_opt", "std")).reset_index()
        axes[0].errorbar(
            s.reps, s.p, yerr=s.sd.fillna(0), marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)], linewidth=1.2, markersize=4,
            capsize=2, label=f"{P} processes"
        )
        sf = g.groupby("reps").agg(p=("p_feasible", "mean"), sd=("p_feasible", "std")).reset_index()
        axes[1].errorbar(
            sf.reps, sf.p, yerr=sf.sd.fillna(0), marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)], linewidth=1.2, markersize=4,
            capsize=2, label=f"{P} processes"
        )
    axes[0].set_title("(a) Optimal-solution probability")
    axes[1].set_title("(b) Feasible-solution probability")
    axes[0].set_yscale("log")
    # Keep autoscaling but guard against zero on log axis.
    positive = df.loc[df.p_opt > 0, "p_opt"]
    if len(positive):
        lo = max(1e-8, float(positive.min()) / 3.0)
        hi = min(1.0, float(positive.max()) * 3.0)
        axes[0].set_ylim(lo, hi)
    axes[0].set_ylabel(r"$P_{best}$")
    axes[1].set_ylabel(r"$P_{feas}$")
    axes[1].set_ylim(0, min(1.0, max(0.1, float(df.p_feasible.max()) * 1.25)))
    for ax in axes:
        ax.set_xlabel("QAOA depth, p")
        ax.set_xticks(sorted(df.reps.unique()))
        _grid(ax)
        ax.legend()
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig01_mastroianni_qaoa_reproduction.png")


def plot_risk_pareto(df, outdir):
    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    styles = {
        0.0: ("darkred", "o", "-"),
        0.45: ("tab:blue", "s", "--"),
        0.75: ("tab:green", "^", "-."),
    }
    for rb, g in df.groupby("risk_blend"):
        p = g[g.pareto].drop_duplicates(subset=["carbon_kg", "cost_usd"]).sort_values("carbon_kg")
        color, marker, ls = styles.get(float(rb), (None, "o", "-"))
        ax.plot(
            1000 * p.carbon_kg, 1000 * p.cost_usd,
            marker=marker, linestyle=ls, color=color,
            linewidth=1.3, markersize=4.0,
            label=f"CVaR blend = {rb:.2f}",
        )
    ax.set_xlabel(r"Operational carbon (g CO$_2$e)")
    ax.set_ylabel(r"Electricity cost ($\times 10^{-3}$ USD)")
    ax.set_title("Risk-aware cost-carbon Pareto frontier", fontweight="bold")
    _grid(ax)
    ax.legend()
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig02_risk_aware_pareto.png")


def plot_ood_violin(raw, summary, outdir):
    order = summary.sort_values("cvar90_carbon_kg").algorithm.tolist()
    data = [1000 * raw.loc[raw.algorithm == m, "carbon_kg"].to_numpy() for m in order]
    pos = np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    vp = ax.violinplot(data, positions=pos, showmeans=True, showmedians=True, showextrema=True, widths=0.78)
    # Keep the styling visibly code-generated and close to ordinary Matplotlib output.
    for body in vp["bodies"]:
        body.set_facecolor("lightblue")
        body.set_edgecolor("blue")
        body.set_alpha(0.45)
    if "cmeans" in vp:
        vp["cmeans"].set_color("tab:orange")
        vp["cmeans"].set_linewidth(1.0)
    if "cmedians" in vp:
        vp["cmedians"].set_color("navy")
        vp["cmedians"].set_linewidth(1.0)
    for key in ("cbars", "cmins", "cmaxes"):
        if key in vp:
            vp[key].set_color("blue")
            vp[key].set_linewidth(0.8)
    cvar = [1000 * float(summary.loc[summary.algorithm == m, "cvar90_carbon_kg"].iloc[0]) for m in order]
    ax.plot(pos, cvar, "rD", markersize=4.5, label=r"CVaR$_{0.90}$")
    ax.set_xticks(pos)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel(r"OOD operational carbon (g CO$_2$e)")
    ax.set_title("Out-of-distribution carbon-emission distribution", fontweight="bold")
    _grid(ax, "y")
    handles = [
        Patch(facecolor="lightblue", edgecolor="blue", alpha=0.45, label="Scenario distribution"),
        Line2D([0], [0], color="tab:orange", linewidth=1.0, label="Mean"),
        Line2D([0], [0], color="navy", linewidth=1.0, label="Median"),
        Line2D([0], [0], marker="D", color="r", linestyle="None", markersize=4.5, label=r"CVaR$_{0.90}$"),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=2, frameon=True,
              framealpha=0.92, handlelength=1.5, columnspacing=0.9,
              borderpad=0.35, labelspacing=0.3, fontsize=7.2)
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig03_ood_carbon_distribution.png")


def plot_decomposition_scaling(df, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    ax = axes[0]
    l1, = ax.plot(df.jobs, df.direct_qubits, "ro-", linewidth=1.2, markersize=4, label="Direct QUBO")
    l2, = ax.plot(df.jobs, df.topk_qubits, "bs--", linewidth=1.2, markersize=4, label="Top-K reduction")
    l3, = ax.plot(df.jobs, df.fixed_max_qubits, "g^-.", linewidth=1.2, markersize=4, label="Fixed batches")
    l4, = ax.plot(df.jobs, df.qbcd_max_qubits, "kd-", linewidth=1.2, markersize=4, label="QBCD")
    budget = int(df.qbcd_max_qubits.max())
    l5 = ax.axhline(budget, color="black", linestyle=":", linewidth=0.9, label=f"Qubit budget = {budget}")
    ax.set_yscale("log")
    ax.set_xlabel("Number of jobs")
    ax.set_ylabel("Logical variables")
    ax.set_title("(a) QUBO size scaling")
    _grid(ax)
    ax.legend(handles=[l1, l2, l3, l4, l5], loc="upper left", frameon=True,
              framealpha=0.92, borderpad=0.3, labelspacing=0.25,
              handlelength=1.7, fontsize=7.0)

    ax = axes[1]
    q1, = ax.plot(df.jobs, 100 * df.conflict_capture, "bo-", linewidth=1.2, markersize=4, label="QBCD")
    q2, = ax.plot(df.jobs, 100 * df.fixed_conflict_capture, "rs--", linewidth=1.2, markersize=4, label="Fixed batches")
    ax.set_xlabel("Number of jobs")
    ax.set_ylabel("Conflict weight retained (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(b) Interaction preservation")
    _grid(ax)
    ax.legend(handles=[q1, q2], loc="upper right", frameon=True,
              framealpha=0.92, borderpad=0.3, labelspacing=0.25,
              handlelength=1.7, fontsize=7.2)
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig04_qbcd_scalability.png")


def plot_warm_start_ablation(df, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.35))
    style = {
        "Standard": ("black", "o", "-"),
        "Continuous warm": ("blue", "s", "--"),
        "Feasible-seed warm": ("green", "^", "- .".replace(" ", "")),
    }
    legend_handles = []
    for mode, g in df.groupby("mode"):
        s = g.groupby("reps").agg(
            p=("p_opt", "mean"), sd=("p_opt", "std"),
            gap=("expected_gap", "mean"), gsd=("expected_gap", "std")
        ).reset_index()
        color, marker, ls = style[mode]
        h = axes[0].errorbar(s.reps, s.p, yerr=s.sd.fillna(0), color=color, marker=marker,
                             linestyle=ls, linewidth=1.2, markersize=4, capsize=2, label=mode)
        axes[1].errorbar(s.reps, s.gap, yerr=s.gsd.fillna(0), color=color, marker=marker,
                         linestyle=ls, linewidth=1.2, markersize=4, capsize=2, label=mode)
        legend_handles.append(h)
    axes[0].set_title("(a) Optimal-state probability")
    axes[1].set_title("(b) Expected QUBO-energy gap")
    axes[0].set_ylabel(r"$P(\mathrm{optimal})$")
    axes[1].set_ylabel("Energy gap")
    axes[0].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("QAOA depth, p")
        ax.set_xticks(sorted(df.reps.unique()))
        _grid(ax)
    axes[1].legend(legend_handles, [h.get_label() for h in legend_handles],
                   loc="upper right", ncol=1, frameon=True, framealpha=0.92,
                   borderpad=0.3, labelspacing=0.25, handlelength=1.7,
                   fontsize=7.2)
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig05_warm_start_ablation.png")


def plot_schedule_carbon_map(instance, result, outdir):
    regions = sorted(instance.signals.region.unique())
    slots = sorted(instance.signals.slot.unique())
    carbon = np.vstack([
        instance.signals[instance.signals.region == r].sort_values("slot").carbon_kg_kwh.to_numpy()
        for r in regions
    ])
    load = np.zeros_like(carbon)
    rix = {r: i for i, r in enumerate(regions)}
    for c in result.assignments:
        load[rix[c.region], int(c.slot)] += c.demand_units

    region_names = {"R1": "Bay Area", "R2": "Los Angeles", "R3": "Sacramento"}
    labels = [region_names.get(r, r) for r in regions]

    # Two ordinary heatmaps are more interpretable and less decorative than overlaying
    # hollow circles on the carbon field.
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 4.8), sharex=True)
    im0 = axes[0].imshow(carbon, aspect="auto", origin="lower", cmap="YlOrRd", interpolation="nearest")
    axes[0].set_yticks(range(len(regions)))
    axes[0].set_yticklabels(labels)
    axes[0].set_ylabel("Region")
    axes[0].set_title("(a) Grid carbon intensity")
    cb0 = fig.colorbar(im0, ax=axes[0], pad=0.015, fraction=0.025, aspect=28)
    cb0.set_label(r"kg CO$_2$/kWh", fontsize=8)
    cb0.ax.tick_params(labelsize=7.5, length=2.5)

    im1 = axes[1].imshow(load, aspect="auto", origin="lower", cmap="Blues", interpolation="nearest")
    axes[1].set_yticks(range(len(regions)))
    axes[1].set_yticklabels(labels)
    axes[1].set_ylabel("Region")
    axes[1].set_xlabel("Hour of day")
    axes[1].set_title(f"(b) Scheduled compute demand: {result.algorithm}")
    cb1 = fig.colorbar(im1, ax=axes[1], pad=0.015, fraction=0.025, aspect=28)
    cb1.set_label("Demand units", fontsize=8)
    cb1.ax.tick_params(labelsize=7.5, length=2.5)
    axes[1].set_xticks(np.arange(0, len(slots), 2))
    axes[1].set_xticklabels([str(slots[i]) for i in range(0, len(slots), 2)])
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig06_spatiotemporal_schedule.png")


def plot_ood_ecdf(raw, summary, outdir):
    order = summary.sort_values("cvar90_carbon_kg").algorithm.tolist()
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    for m in order:
        x = np.sort(1000 * raw.loc[raw.algorithm == m, "carbon_kg"].to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", linewidth=1.2, label=m)
    ax.axhline(0.90, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel(r"OOD operational carbon (g CO$_2$e)")
    ax.set_ylabel("Empirical cumulative probability")
    ax.set_title("OOD carbon-emission ECDF", fontweight="bold")
    _grid(ax)
    ax.legend(loc="best")
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig07_ood_carbon_ecdf.png")


def plot_ambiguity_trace(df, outdir):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(df.epoch, df.rho_carbon, "o-", linewidth=1.3, markersize=4, label="Carbon")
    ax.plot(df.epoch, df.rho_price, "s--", linewidth=1.3, markersize=4, label="Price")
    ax.plot(df.epoch, df.rho_renew, "^-.", linewidth=1.3, markersize=4, label="Renewable")
    ax.set_xlabel("Refinement epoch")
    ax.set_ylabel(r"Ambiguity radius, $\rho$")
    ax.set_title("Adaptive ambiguity-radius refinement", fontweight="bold")
    _grid(ax)
    ax.legend()
    fig.tight_layout()
    _save(fig, Path(outdir) / "fig08_ambiguity_refinement.png")
