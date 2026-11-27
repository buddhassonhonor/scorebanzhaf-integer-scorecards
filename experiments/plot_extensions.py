#!/usr/bin/env python3
"""
Generate publication-grade Figure 5 (.png and .pdf, 300 DPI) for IEEE TNNLS:
  (a) Mutually exclusive one-hot block audit across 4 real datasets
      (out-of-manifold Bernoulli probability eliminated to 0.0% + attribution shift)
      with inset showing Hybrid Block-BCD/PS-DP stability on skewed interior-root blocks.
  (b) Cross-paradigm local attribution comparison on FasterRisk scorecards
      (runtime vs. exactness error against exact target).
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "experiments" / "extensions_results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12.5,
    "axes.titlesize": 14.5,
    "axes.labelsize": 13.5,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 11.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig5() -> None:
    df_oh = pd.read_csv(EXT_DIR / "exp_a2_onehot_summary.csv")
    df_stab = pd.read_csv(EXT_DIR / "exp_a1_interior_stability.csv")
    with open(EXT_DIR / "extensions_summary.json", "r", encoding="utf-8") as f:
        summ = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8))

    # --- Panel (a): Real-Data One-Hot Out-of-Manifold Mass & Shift ---
    ds_labels = {
        "German_Credit": "German\nCredit",
        "Adult": "Adult\nIncome",
        "Bank_Marketing": "Bank\nMarketing",
        "Heart_Disease": "Heart\nDisease",
    }
    x = np.arange(len(df_oh))
    mass_pct = df_oh["out_of_manifold_mass"].to_numpy() * 100.0
    linf_pct = df_oh["linf_shift_vs_bernoulli"].to_numpy() * 100.0
    kts = df_oh["kendall_vs_bernoulli"].to_numpy()

    w = 0.36
    b1 = ax1.bar(
        x - w / 2, mass_pct, width=w, color="#D55E00", edgecolor="#222222", linewidth=0.9,
        label="Bernoulli Out-of-Manifold Mass (%)",
    )
    b2 = ax1.bar(
        x + w / 2, linf_pct, width=w, color="#0072B2", hatch="//", edgecolor="#222222", linewidth=0.9,
        label=r"Attribution $L_\infty$ Shift $\times 100$ vs. Block",
    )
    ax1.axhline(0.0, color="#222222", linewidth=1.0)
    for idx_b, (bar, v) in enumerate(zip(b1, mass_pct)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.8,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#A04000",
        )
    for idx_b, (bar, v, kt) in enumerate(zip(b2, linf_pct, kts)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.8,
            f"{v/100:.2f}\n($\\tau$={kt:.2f})", ha="center", va="bottom", fontsize=9.8, color="#004D80",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([ds_labels.get(d, d) for d in df_oh["dataset"]])
    ax1.set_ylim(0, 52.0)
    ax1.set_ylabel("Invalid Prior Mass (%) / Scaled Shift")
    ax1.set_title("(a) One-Hot Manifold Violation & Block-ScoreBanzhaf Audit")
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Inset: Skewed Interior-Root Multinomial Stability (G=10..80)
    inset = ax1.inset_axes([0.55, 0.60, 0.42, 0.34])
    sk = df_stab[df_stab["regime"] == "Skewed_Interior_K4"].sort_values("G")
    inset.plot(
        sk["G"], np.maximum(sk["err_forward_capped"], 1e-16),
        color="#D55E00", marker="s", linestyle="--", linewidth=2.0, markersize=5.5,
        label="Fwd-Only",
    )
    inset.plot(
        sk["G"], np.maximum(sk["err_hybrid"], 1e-16),
        color="#0072B2", marker="o", linestyle="-", linewidth=2.2, markersize=5.5,
        label="Hybrid Block",
    )
    inset.set_yscale("log")
    inset.set_ylim(5e-17, 5e1)
    inset.set_xticks([10, 20, 40, 80])
    inset.set_title("Skewed Interior-Root ($K_g=4$)", fontsize=9.5, pad=3)
    inset.set_xlabel("Blocks $G$", fontsize=9.0, labelpad=1)
    inset.set_ylabel("Max Err.", fontsize=9.0, labelpad=1)
    inset.tick_params(labelsize=8.5)
    inset.grid(True, alpha=0.25)
    inset.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.9)

    # --- Panel (b): End-to-End FasterRisk Local Attribution Paradigm Comparison ---
    fr = summ["paradigm_comp_mean"]["FasterRisk"]
    # Plot exact & approximate local attribution methods on FasterRisk scorecards
    # Floor exact numerical errors at 1e-16 for log plotting
    methods = [
        ("ScoreBanzhaf BCD\n(Exact Banzhaf)", fr["t_loc_bcd_ms"], 1.0e-16, "#0072B2", "*", 300, (-22, 62)),
        ("Banzhaf-Owen DP\n(Exact Grouped)", fr["t_loc_bo_dp_ms"], max(fr["err_bo_dp_vs_ex"], 2.5e-16), "#005580", "P", 150, (18, 95)),
        ("2D-DP SHAP\n(Exact Shapley)", fr["t_loc_shap_ms"], 1.0e-16, "#009E73", "D", 120, (36, 48)),
        ("Exact Owen\n(Enum. Grouped)", fr["t_loc_owen_ms"], 1.0e-16, "#CC79A7", "X", 140, (-55, 48)),
        ("Local Kernel Banzhaf\n($M=1$k)", fr["t_loc_kb_1k_ms"], fr["err_kb1k_vs_bcd"], "#B87400", "^", 140, (-12, -38)),
        ("Local MC Banzhaf\n($M=1$k)", fr["t_loc_mc_1k_ms"], fr["err_mc1k_vs_bcd"], "#D55E00", "s", 110, (12, 8)),
        ("Local MC Banzhaf\n($M=10$k)", fr["t_loc_mc_10k_ms"], fr["err_mc10k_vs_bcd"], "#D55E00", "s", 110, (-10, -40)),
        ("KernelSHAP\n($M=1$k)", fr["t_loc_kshap_1k_ms"], fr["err_kshap_vs_shap"], "#555555", "v", 130, (-28, -44)),
    ]

    for lbl, t_ms, err, col, mk, sz, offs in methods:
        ax2.scatter([t_ms], [err], color=col, marker=mk, s=sz, edgecolors="#222222", linewidths=0.8, zorder=5)
        ax2.annotate(
            lbl, xy=(t_ms, err), xytext=offs, textcoords="offset points",
            fontsize=9.8, fontweight="bold" if "ScoreBanzhaf" in lbl else "normal",
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0) if abs(offs[0]) > 20 or abs(offs[1]) > 20 else None,
        )

    ax2.axhline(1e-15, color="#0072B2", linestyle=":", linewidth=1.2, alpha=0.6)
    ax2.text(0.052, 2.2e-15, "Machine Precision (Exact)", fontsize=10.0, color="#005080")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.045, 28.0)
    ax2.set_ylim(3e-17, 1.0)
    ax2.set_xlabel("Mean Local Runtime per Instance (ms, log)")
    ax2.set_ylabel(r"Max Attribution Error $L_\infty$ vs. Exact Target (log)")
    ax2.set_title("(b) FasterRisk Scorecard Cross-Paradigm Audit (Local)")
    ax2.grid(True, which="major", alpha=0.28)

    plt.tight_layout(w_pad=2.6)
    fig.savefig(FIG_DIR / "fig5_onehot_and_paradigm_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_onehot_and_paradigm_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig5_onehot_and_paradigm_comparison.png and .pdf")


if __name__ == "__main__":
    make_fig5()
