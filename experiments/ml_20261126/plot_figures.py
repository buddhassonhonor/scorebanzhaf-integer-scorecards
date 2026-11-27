#!/usr/bin/env python3
"""
Generate 4 publication-ready 300-DPI multi-panel figures (.png and .pdf)
for ScoreBanzhaf (eng159) directly from saved CSV/JSON experimental outputs.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("/working_dir/c_68be0c8ff7eb995f/eng159")
EXP_DIR = ROOT / "experiments" / "ml_20261126"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "figure.titlesize": 18,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

GERMAN_LABELS = {
    "checking=A14": "No Checking Acct (-5)",
    "checking=A11": "Checking < 0 DM (+4)",
    "credit_hist=A30": "No Credits/Paid (+4)",
    "credit_hist=A34": "Critical Hist/Other (-4)",
    "employment=A72": "Employed < 1 yr (+3)",
    "duration>=12": "Duration >= 12 mo (+3)",
    "checking=A12": "Checking 0-200 DM (+2)",
    "credit_amt>=3.9e+03": "Amount >= 3.9k DM (+2)",
    "other_plans=A143": "No Other Plans (-2)",
    "other_plans=A141": "Bank Installment (+2)",
    "credit_hist=A31": "All Paid This Bank (+2)",
    "duration>=18": "Duration >= 18 mo (+2)",
    "savings=A61": "Savings < 100 DM (+2)",
    "purpose=A43": "Purpose: Radio/TV (-2)",
    "savings=A65": "Savings Unknown (-2)",
    "property=A124": "No Property (+1)",
    "housing=A152": "Own Housing (-1)",
    "duration>=24": "Duration >= 24 mo (+1)",
}

HEART_LABELS = {
    "ca>=1": "Vessels ca >= 1",
    "thal>=7": "Thalassemia >= 7",
    "cp>=4": "Asymptomatic CP",
    "oldpeak>=0.8": "ST Depress >= 0.8",
    "exang>0": "Exercise Angina",
    "slope>=2": "ST Slope >= 2",
    "thalach>=1.5e+02": "Max HR >= 150",
    "sex>0": "Male Sex",
    "age>=56": "Age >= 56",
}


def clean_gc(name: str) -> str:
    return GERMAN_LABELS.get(name, name.replace("_", " "))


def clean_hd(name: str) -> str:
    return HEART_LABELS.get(name, name.replace("_", " "))


def make_fig1() -> None:
    df_stab = pd.read_csv(EXP_DIR / "exp3_stability.csv")
    df_sc = pd.read_csv(EXP_DIR / "table3_scalability_d.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    colors_d = {30: "#D55E00", 80: "#CC79A7", 120: "#882255"}
    markers_d = {30: "s", 80: "^", 120: "D"}
    for d_val in [30, 80, 120]:
        sub = df_stab[df_stab["d"] == d_val].groupby("p_prior")["err_fwd"].mean()
        ax1.plot(
            sub.index, np.maximum(sub.values, 1e-16),
            label=f"Forward-Only ($d={d_val}$)",
            color=colors_d[d_val], marker=markers_d[d_val],
            linestyle="--", linewidth=2.3, markersize=8,
        )
    sub_bcd = df_stab[df_stab["d"] == 120].groupby("p_prior")["err_bcd"].max()
    ax1.plot(
        sub_bcd.index, np.maximum(sub_bcd.values, 1e-16),
        label=r"ScoreBanzhaf BCD (all $d \leq 120$)",
        color="#0072B2", marker="o", linestyle="-", linewidth=3.0, markersize=9,
    )
    ax1.axvline(0.5, color="#555555", linestyle=":", linewidth=1.8)
    ax1.text(0.515, 1e-6, "$p = 0.5$\nStability\nBoundary", fontsize=13, color="#333333")
    ax1.set_yscale("log")
    ax1.set_ylim(5e-17, 1e17)
    ax1.set_xlabel("Feature Prior Probability ($p$)")
    ax1.set_ylabel("Max Absolute Attribution Error (log)")
    ax1.set_title("(a) Deconvolution Numerical Stability")
    ax1.grid(True, which="major", alpha=0.28)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax2.plot(
        df_sc["d"], df_sc["t_naive_ms"],
        label=r"Naive-DP $\mathcal{O}(d^2 W)$", color="#D55E00", marker="s",
        linestyle="-.", linewidth=2.5, markersize=8,
    )
    ax2.plot(
        df_sc["d"], df_sc["t_psdp_ms"],
        label=r"PS-DP $\mathcal{O}(d W \log d)$", color="#009E73", marker="^",
        linestyle="--", linewidth=2.5, markersize=8,
    )
    ax2.plot(
        df_sc["d"], df_sc["t_bcd_ms"],
        label=r"ScoreBanzhaf BCD $\mathcal{O}(d W)$", color="#0072B2", marker="o",
        linestyle="-", linewidth=3.0, markersize=9,
    )
    ex_sub = df_sc.dropna(subset=["t_exhaustive_ms"])
    ax2.plot(
        ex_sub["d"], ex_sub["t_exhaustive_ms"],
        label=r"Exhaustive $\mathcal{O}(d \cdot 2^d)$", color="#444444", marker="x",
        linestyle=":", linewidth=2.5, markersize=9,
    )
    d200 = df_sc.iloc[-1]
    ax2.annotate(
        f"{d200['speedup_vs_naive']:.1f}x faster\n({d200['t_bcd_ms']:.2f} ms)",
        xy=(d200["d"], d200["t_bcd_ms"]),
        xytext=(105, 0.22),
        fontsize=13, fontweight="bold", color="#0072B2",
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=2.0),
    )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of Scorecard Features ($d$)")
    ax2.set_ylabel("Wall-Clock Runtime (ms, log)")
    ax2.set_title("(b) Exact Attribution Scaling ($d = 10$ to $200$)")
    ax2.grid(True, which="major", alpha=0.28)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    plt.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig1_stability_and_scaling.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_stability_and_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    df_p = pd.read_csv(EXP_DIR / "table2_pareto_sampling.csv")
    df_ab = pd.read_csv(EXP_DIR / "table4_ablations.csv")
    df_sc = pd.read_csv(EXP_DIR / "table3_scalability_d.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    mc = df_p[df_p["method"].str.startswith("MC_")]
    kb = df_p[df_p["method"].str.startswith("Kernel_")]
    bcd = df_p[df_p["method"] == "ScoreBanzhaf_BCD"].iloc[0]

    ax1.errorbar(
        mc["runtime_ms_mean"], mc["linf_err_mean"],
        yerr=mc["linf_err_std"] * 0.5,
        label="Monte Carlo Banzhaf (MSR)", color="#D55E00",
        marker="s", linestyle="--", linewidth=2.4, markersize=9, capsize=4,
    )
    ax1.errorbar(
        kb["runtime_ms_mean"], kb["linf_err_mean"],
        yerr=kb["linf_err_std"] * 0.5,
        label="Kernel Banzhaf", color="#009E73",
        marker="^", linestyle="-.", linewidth=2.4, markersize=9, capsize=4,
    )
    ax1.scatter(
        [bcd["runtime_ms_mean"]], [max(bcd["linf_err_mean"], 1e-16)],
        color="#0072B2", marker="*", s=340, zorder=10,
        label="ScoreBanzhaf BCD (Exact)",
    )
    for _, row in kb.iterrows():
        b_lbl = f"$M={int(row['budget'])//1000}$k"
        ax1.annotate(
            b_lbl, (row["runtime_ms_mean"], row["linf_err_mean"]),
            xytext=(6, -18), textcoords="offset points", fontsize=12, color="#007050",
        )
    ax1.annotate(
        f"Exact ({bcd['runtime_ms_mean']:.2f} ms,\nerr = {bcd['linf_err_mean']:.1e})",
        xy=(bcd["runtime_ms_mean"], 1.5e-16),
        xytext=(0.75, 1e-12),
        fontsize=13, fontweight="bold", color="#0072B2",
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=2.0),
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(3e-17, 1.0)
    ax1.set_xlim(0.1, 45)
    ax1.set_xlabel("Mean Runtime per Scorecard (ms, log)")
    ax1.set_ylabel(r"Max Attribution Error $L_\infty$ (log)")
    ax1.set_title("(a) Accuracy-Time Pareto Frontier (10 Datasets)")
    ax1.grid(True, which="major", alpha=0.28)
    ax1.legend(loc="center right", frameon=True, framealpha=0.92)

    labels = [
        "PS-DP vs Naive\n($d=50$, $1\\,\\tau$)",
        "BCD vs Naive\n($d=50$, $1\\,\\tau$)",
        "BCD vs Naive\n($d=200$, $1\\,\\tau$)",
        "BCD+Reuse vs BCD\n($d=50$, $50\\,\\tau$)",
        "BCD+Reuse vs Naive\n($d=50$, $50\\,\\tau$)",
    ]
    vals = [
        float(df_ab.iloc[1]["speedup_vs_naive"]),
        float(df_ab.iloc[3]["speedup_vs_naive"]),
        float(df_sc.iloc[-1]["speedup_vs_naive"]),
        float(df_ab.iloc[5]["runtime_ms"] / df_ab.iloc[6]["runtime_ms"]),
        float(df_ab.iloc[6]["speedup_vs_naive"]),
    ]
    bar_colors = ["#009E73", "#56B4E9", "#0072B2", "#E69F00", "#D55E00"]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=bar_colors, edgecolor="#222222", linewidth=1.0, height=0.62)
    ax2.set_xscale("log")
    ax2.set_xlim(1, 450)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Exact Speedup Factor (log scale)")
    ax2.set_title("(b) Structural Ablation & Amortization Gains")
    ax2.grid(True, axis="x", which="major", alpha=0.28)
    for bar, v in zip(bars, vals):
        ax2.text(v * 1.12, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}x",
                 va="center", ha="left", fontsize=14, fontweight="bold")

    plt.tight_layout(w_pad=2.8)
    fig.savefig(FIG_DIR / "fig2_pareto_and_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_pareto_and_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    df_sf = pd.read_csv(EXP_DIR / "exp6_heart_site_features.csv")
    df_mt = pd.read_csv(EXP_DIR / "exp7_german_multithreshold.csv", index_col=0)
    df_gc = pd.read_csv(EXP_DIR / "table6_case_study_german.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.0))

    df_sf["max_abs"] = df_sf[["Cleveland", "Hungarian", "Switzerland", "VA_LongBeach"]].abs().max(axis=1)
    top6_hd = df_sf.sort_values("max_abs", ascending=False).head(6).iloc[::-1]
    y_pos = np.arange(len(top6_hd))
    h = 0.19
    site_cfg = [
        ("Cleveland", "#0072B2", ""),
        ("Hungarian", "#009E73", "//"),
        ("Switzerland", "#E69F00", ".."),
        ("VA_LongBeach", "#D55E00", "xx"),
    ]
    for k, (sname, col, hatch) in enumerate(site_cfg):
        lbl = "VA Long Beach" if sname == "VA_LongBeach" else sname
        ax1.barh(
            y_pos + (k - 1.5) * h, top6_hd[sname].values,
            height=h, color=col, hatch=hatch, edgecolor="#222222", linewidth=0.7, label=lbl,
        )
    ax1.axvline(0.0, color="#222222", linewidth=1.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([clean_hd(f) for f in top6_hd["feature"]])
    ax1.set_xlabel("Exact Product-Measure Banzhaf Attribution")
    ax1.set_title("(a) 4-Hospital Shift Audit (Heart Disease)")
    ax1.grid(True, axis="x", alpha=0.28)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)

    top6_gc = df_gc.head(6)["feature"].tolist()
    taus = df_mt.index.values.astype(int)
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    lstyles = ["-", "--", "-.", ":", "-", "--"]
    for idx, fname in enumerate(top6_gc):
        ax2.plot(
            taus, df_mt[fname].values,
            label=clean_gc(fname), color=palette[idx],
            linestyle=lstyles[idx], linewidth=2.5,
        )
    ax2.axvline(4, color="#222222", linestyle="--", linewidth=1.8)
    ax2.annotate(
        r"Operating $\tau = 4$",
        xy=(4.0, 0.28),
        xytext=(10.2, 0.30),
        fontsize=13, fontweight="bold", color="#222222",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.8),
    )
    ax2.axhline(0.0, color="#555555", linewidth=1.0, alpha=0.7)
    ax2.set_xlim(-12, 22)
    ax2.set_ylim(-0.52, 0.40)
    ax2.set_xlabel(r"Scorecard Decision Threshold ($\tau$)")
    ax2.set_ylabel("Exact Global Banzhaf Value")
    ax2.set_title(r"(b) $\mathcal{O}(1)$ Multi-Threshold Profile (German Credit)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="lower right", fontsize=11.5, frameon=True, framealpha=0.94)

    plt.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig3_prior_shift_and_multithreshold.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_prior_shift_and_multithreshold.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    df_gc = pd.read_csv(EXP_DIR / "table6_case_study_german.csv")
    df_int = pd.read_csv(EXP_DIR / "exp7_german_interactions.csv", index_col=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    df_gc["max_loc"] = np.maximum(df_gc["local_denied"].abs(), df_gc["local_approved"].abs())
    top8 = df_gc.sort_values("max_loc", ascending=False).head(8).iloc[::-1]
    y_pos = np.arange(len(top8))
    h = 0.36
    ax1.barh(
        y_pos + h / 2, top8["local_denied"].values,
        height=h, color="#D55E00", edgecolor="#222222", linewidth=0.8,
        label="Denied Applicant (Score $6 \\geq 4$)",
    )
    ax1.barh(
        y_pos - h / 2, top8["local_approved"].values,
        height=h, color="#0072B2", hatch="//", edgecolor="#222222", linewidth=0.8,
        label="Approved Applicant (Score $3 < 4$)",
    )
    ax1.axvline(0.0, color="#222222", linewidth=1.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([clean_gc(f) for f in top8["feature"]], fontsize=12.5)
    ax1.set_ylim(-0.7, 7.8)
    ax1.set_xlabel("Exact Local Interventional Banzhaf Value")
    ax1.set_title("(a) Local Explanations: Denied vs. Approved")
    ax1.grid(True, axis="x", alpha=0.28)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.15),
        ncol=1, fontsize=12.5, frameon=True, framealpha=0.95,
    )

    top8_names = df_gc.head(8)["feature"].tolist()
    mat = df_int.loc[top8_names, top8_names].values
    short_names = [clean_gc(f).split(" (")[0] for f in top8_names]
    vmax = max(0.05, float(np.max(np.abs(mat))))
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_xticks(np.arange(len(short_names)))
    ax2.set_yticks(np.arange(len(short_names)))
    ax2.set_xticklabels(short_names, rotation=38, ha="right", fontsize=11.5)
    ax2.set_yticklabels(short_names, fontsize=11.5)
    for i in range(len(short_names)):
        for j in range(len(short_names)):
            val = mat[i, j]
            if i == j:
                txt = "--"
                col = "#666666"
            else:
                txt = f"{val:+.2f}"
                col = "white" if abs(val) > 0.55 * vmax else "#111111"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=10.5, color=col)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label(r"Exact Pairwise Interaction $\mathcal{I}_{ij}$", fontsize=13)
    ax2.set_title("(b) Exact Pairwise Banzhaf Interactions (German)")

    plt.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig4_case_study_interactions.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_case_study_interactions.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Regenerated all 4 polished 300-DPI figures.")
