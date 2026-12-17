"""Generate publication-quality 300-DPI figures for IEEE paper and GitHub README.

Includes:
- fig1_architecture: Two-stage Modified Logistic Regression architecture highlighting Auto-tau
- fig2_dataset_eda: Class imbalance and single-modality F1 gap vs. Modified LogReg (Auto-tau)
- fig3_benchmark_comparison: Fairly CV-tuned baselines vs. Modified LogReg
- fig4_selective_biopsy_pareto: Two-panel Pareto frontier + Stage-1 Reliability Diagram (ECE)
- fig5_modality_weights_and_biopsy: Learned alpha_c weights + per-disease biopsy rates (Auto-tau & tau=0.95)
- fig6_confusion_matrix: Aggregated confusion matrices (Early-Fusion LogRegCV vs. Modified LogReg Auto-tau)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
PAPER_FIG_DIR = Path("paper") / "figures"

NAVY = "#0F172A"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"
LIGHT_BLUE = "#DBEAFE"
LIGHT_TEAL = "#CCFBF1"
LIGHT_AMBER = "#FEF3C7"
LIGHT_GREEN = "#DCFCE7"
GREEN = "#15803D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": NAVY,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf")


def draw_box(ax, x, y, w, h, title, subtitle="", fc="white", ec=NAVY, title_color=NAVY, lw=1.6, fontsize=9.2):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=fontsize - 1.5, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, color=NAVY, label="", lx=None, ly=None, label_color=None):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=1.6),
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
        )


def make_fig1_architecture(bench_df: pd.DataFrame) -> None:
    dg_auto = bench_df.loc[bench_df["Model"] == "Modified LogReg (Auto-tau)"].iloc[0]
    saved_pct = dg_auto["Biopsy_Saved"] * 100
    acc_pct = dg_auto["Accuracy_Mean"] * 100
    skip_acc = dg_auto["Skipped_Acc"] * 100

    fig, ax = plt.subplots(figsize=(12.2, 5.1))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.add_patch(patches.FancyBboxPatch((2.55, 2.72), 5.45, 2.22, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=1.1, ls="--"))
    ax.text(2.72, 4.76, "STAGE 1: Non-Invasive Clinical Screening (No Biopsy)", fontsize=8.8, fontweight="bold", color=BLUE, ha="left")

    ax.add_patch(patches.FancyBboxPatch((2.55, 0.24), 7.50, 2.04, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor="#F0FDFA", edgecolor="#5EEAD4", lw=1.1, ls="--"))
    ax.text(2.72, 2.06, "STAGE 2: Selective Biopsy & Fusion", fontsize=8.5, fontweight="bold", color=TEAL, ha="left")

    draw_box(ax, 0.15, 1.98, 1.95, 1.38, "Patient Record", "34 Attributes\n(12 Clinical + 22 Biopsy)", fc="#F1F5F9", ec=NAVY)
    draw_box(ax, 2.75, 3.12, 2.25, 1.28, r"Clinical LogReg ($f_C$)", "12 Clinical Features\nMedian Impute + L2 ($C_C$)", fc=LIGHT_BLUE, ec=BLUE, title_color=BLUE)
    draw_box(ax, 5.58, 3.12, 2.22, 1.28, "Confidence Gate", r"$\mathrm{conf} = \max_c\, p_C(c\mid x_C)$" + "\nInner-CV Auto-" + r"$\tau$", fc=LIGHT_AMBER, ec=AMBER, title_color="#92400E")
    draw_box(
        ax,
        8.85,
        3.14,
        3.95,
        1.24,
        "Immediate Clinical Diagnosis",
        f"Avoids {saved_pct:.1f}% of biopsies (Auto-τ)\nStage-1 Accuracy on skipped: {skip_acc:.2f}%",
        fc=LIGHT_GREEN,
        ec=GREEN,
        title_color=GREEN,
    )

    draw_box(ax, 2.75, 0.56, 2.38, 1.28, r"Biopsy LogReg ($f_H$)", "22 Histopathology Features\nStandardize + L2 ($C_H$)", fc=LIGHT_TEAL, ec=TEAL, title_color=TEAL)
    draw_box(
        ax,
        5.82,
        0.56,
        4.05,
        1.28,
        "Class-Specific Log-Linear Fusion",
        r"$\log s_c = \alpha_c \log p_C(c) + (1-\alpha_c)\log p_H(c)$" + "\nLearned " + r"$\alpha_c$" + " per disease via inner OOF CV",
        fc="#E0F2FE",
        ec="#0369A1",
        title_color="#075985",
    )
    draw_box(
        ax,
        10.45,
        0.56,
        2.35,
        1.28,
        "Refined Diagnosis",
        f"Combined Auto-τ Acc:\n{acc_pct:.2f}% (5×10 CV)",
        fc="#EDE9FE",
        ec="#6D28D9",
        title_color="#5B21B6",
    )

    draw_arrow(ax, 2.10, 2.95, 2.75, 3.72, color=BLUE, label=r"$x_C$ (12)", lx=2.16, ly=3.58)
    draw_arrow(ax, 2.10, 2.32, 2.75, 1.22, color=TEAL, label="$x_H$ (22)\nif referred", lx=1.78, ly=1.45)
    draw_arrow(ax, 5.00, 3.76, 5.58, 3.76, color=BLUE, label=r"$p_C$", ly=4.02)
    draw_arrow(ax, 7.80, 3.76, 8.85, 3.76, color=GREEN, label="conf ≥ τ\n(High)", lx=8.32, ly=4.15)
    draw_arrow(ax, 6.69, 3.12, 6.69, 1.84, color=AMBER, label="conf < τ  (Uncertain → Biopsy)", lx=8.28, ly=2.55)
    draw_arrow(ax, 5.13, 1.20, 5.82, 1.20, color=TEAL, label=r"$p_H$", ly=1.46)
    draw_arrow(ax, 9.87, 1.20, 10.45, 1.20, color="#6D28D9")

    ax.text(
        6.50,
        5.22,
        "Two-Stage Modality-Aware Modified Logistic Regression Architecture",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color=NAVY,
    )
    save_fig(fig, "fig1_architecture")


def make_fig2_dataset_eda(pc_df: pd.DataFrame, bench_df: pd.DataFrame) -> None:
    dg_auto = bench_df.loc[bench_df["Model"] == "Modified LogReg (Auto-tau)"].iloc[0]
    bio_auto = dg_auto["Biopsy_Rate"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})
    diseases = pc_df["Short_Name"].tolist()
    y_pos = np.arange(len(diseases))

    counts = pc_df["Support"].to_numpy()
    pcts = pc_df["Support_Pct"].to_numpy() * 100
    colors = [BLUE if c == counts.max() else (CORAL if c == counts.min() else "#3B82F6") for c in counts]
    bars = ax1.barh(y_pos, counts, color=colors, height=0.62, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(diseases, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Number of Patients (Total N = 366)")
    ax1.set_title("(a) Class Imbalance (5.6 : 1 Ratio)")
    ax1.set_xlim(0, 142)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    for bar, c, p in zip(bars, counts, pcts):
        ax1.text(c + 2.2, bar.get_y() + bar.get_height() / 2, f"{c} ({p:.1f}%)", va="center", fontsize=8.8, fontweight="bold")

    w = 0.26
    ax2.barh(y_pos - w, pc_df["Clinical_Only_F1"] * 100, height=w, label="Clinical-Only (12f, 0% bio)", color="#93C5FD")
    ax2.barh(y_pos, pc_df["Histo_Only_F1"] * 100, height=w, label="Biopsy-Only (22f)", color="#5EEAD4")
    ax2.barh(y_pos + w, pc_df["ModLogReg_Auto_F1"] * 100, height=w, label=f"Modified LogReg (Auto-τ, {bio_auto:.1f}% bio)", color=NAVY)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(diseases)
    ax2.invert_yaxis()
    ax2.set_xlim(65, 104.8)
    ax2.set_xlabel("Per-Class F1-Score (%)")
    ax2.set_title("(b) Single-Modality F1 Gap vs. Modified LogReg (Auto-τ)")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3, fontsize=7.6, frameon=True, facecolor="white")

    for i, val in enumerate(pc_df["ModLogReg_Auto_F1"] * 100):
        ax2.text(val + 0.5, y_pos[i] + w, f"{val:.1f}%", va="center", fontsize=8.0, fontweight="bold", color=NAVY)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_dataset_eda")


def make_fig3_benchmark(bench_df: pd.DataFrame) -> None:
    # Sort baselines by Accuracy, keep Modified LogReg variants cleanly at top
    base = bench_df[bench_df["Category"] != "Modified Logistic Regression"].sort_values("Accuracy_Mean")
    dg_order = ["Modified LogReg (tau=0.90)", "Modified LogReg (Auto-tau)", "Modified LogReg (tau=0.95)", "Modified LogReg (Full, tau=1.00)"]
    dg = bench_df.set_index("Model").loc[dg_order].reset_index()
    sub = pd.concat([base, dg], ignore_index=True)

    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    y_pos = np.arange(len(sub))
    h = 0.36

    acc_vals = sub["Accuracy_Mean"].to_numpy() * 100
    f1_vals = sub["MacroF1_Mean"].to_numpy() * 100

    bar_colors_acc, bar_colors_f1 = [], []
    for cat in sub["Category"]:
        if cat == "Modified Logistic Regression":
            bar_colors_acc.append(BLUE)
            bar_colors_f1.append(TEAL)
        elif cat == "Single-Modality":
            bar_colors_acc.append("#94A3B8")
            bar_colors_f1.append("#CBD5E1")
        else:
            bar_colors_acc.append("#64748B")
            bar_colors_f1.append("#94A3B8")

    n_base = len(base)
    ax.axhspan(n_base - 0.5, len(sub) - 0.4, color="#EFF6FF", zorder=0, alpha=0.8)
    ax.barh(y_pos - h / 2, acc_vals, height=h, color=bar_colors_acc)
    ax.barh(y_pos + h / 2, f1_vals, height=h, color=bar_colors_f1)

    ax.set_yticks(y_pos)
    labels = []
    for _, row in sub.iterrows():
        m = row["Model"]
        bio = row["Biopsy_Rate"] * 100
        if "Modified LogReg" in m:
            labels.append(f"{m}  [{bio:.1f}% bio]")
        elif "Clinical-Only" in m:
            labels.append(f"{m}  [0% bio]")
        else:
            labels.append(m)
    ax.set_yticklabels(labels, fontsize=8.6)
    for tick, m in zip(ax.get_yticklabels(), sub["Model"]):
        if "Modified LogReg" in m:
            tick.set_fontweight("bold")
            tick.set_color(BLUE)

    ax.set_xlim(80, 102.8)
    ax.set_xlabel("Nested 5×10 Repeated Stratified CV Score (%)")
    ax.set_title("Benchmark Comparison: Modified Logistic Regression vs. Fairly CV-Tuned Baselines")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)

    for i, (a, f, m) in enumerate(zip(acc_vals, f1_vals, sub["Model"])):
        fw = "bold" if "Modified LogReg" in m else "normal"
        col = BLUE if "Modified LogReg" in m else "#334155"
        ax.text(a + 0.25, y_pos[i] - h / 2, f"{a:.2f}%", va="center", fontsize=7.9, fontweight=fw, color=col)
        ax.text(f + 0.25, y_pos[i] + h / 2, f"{f:.2f}%", va="center", fontsize=7.6, color="#475569")

    legend_handles = [
        patches.Patch(color=BLUE, label="Modified LogReg Accuracy"),
        patches.Patch(color=TEAL, label="Modified LogReg Macro-F1"),
        patches.Patch(color="#64748B", label="CV-Tuned Baseline Accuracy (100% biopsy)"),
        patches.Patch(color="#94A3B8", label="CV-Tuned Baseline Macro-F1"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    fig.tight_layout()
    save_fig(fig, "fig3_benchmark_comparison")


def make_fig4_pareto_and_calibration(curve_df: pd.DataFrame, bench_df: pd.DataFrame, cal: dict) -> None:
    """Two-panel figure: (a) Selective-Biopsy Pareto Trade-off + (b) Stage-1 Reliability Diagram (ECE)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # --- Panel (a): Selective-Biopsy Pareto Frontier ---
    bio = curve_df["Biopsy_Rate"].to_numpy() * 100
    acc = curve_df["Accuracy_Mean"].to_numpy() * 100
    f1 = curve_df["MacroF1_Mean"].to_numpy() * 100

    ax1.plot(bio, acc, "-o", color=BLUE, lw=2.3, markersize=4.8, label="Modified LogReg Overall Accuracy (%)")
    ax1.plot(bio, f1, "--s", color=TEAL, lw=1.9, markersize=4.2, label="Modified LogReg Macro-F1 (%)")

    # Best CV-tuned baseline line
    base_only = bench_df[bench_df["Category"] == "Full-Feature Baseline"]
    best_base = base_only.sort_values("Accuracy_Mean", ascending=False).iloc[0]
    lr_row = bench_df.loc[bench_df["Model"] == "Logistic Regression (CV-Tuned)"].iloc[0]

    ax1.axhline(best_base["Accuracy_Mean"] * 100, color="#7C3AED", ls=":", lw=1.5, label=f"Best CV-Tuned Baseline: {best_base['Model'].replace(' (CV-Tuned)', '')} ({best_base['Accuracy_Mean']*100:.2f}%)")
    ax1.axhline(lr_row["Accuracy_Mean"] * 100, color=CORAL, ls="--", lw=1.2, alpha=0.85, label=f"Early-Fusion LogRegCV ({lr_row['Accuracy_Mean']*100:.2f}%)")
    ax1.axvspan(38, 52, color="#DCFCE7", alpha=0.45, label="Low-Risk Clinical Operating Zone")

    dg_auto = bench_df.loc[bench_df["Model"] == "Modified LogReg (Auto-tau)"].iloc[0]
    dg_95 = bench_df.loc[bench_df["Model"] == "Modified LogReg (tau=0.95)"].iloc[0]

    ax1.scatter(
        [dg_auto["Biopsy_Rate"] * 100, dg_95["Biopsy_Rate"] * 100],
        [dg_auto["Accuracy_Mean"] * 100, dg_95["Accuracy_Mean"] * 100],
        color=[CORAL, GREEN],
        s=90,
        zorder=6,
        edgecolor="white",
        lw=1.5,
    )

    ax1.annotate(
        f"Auto-τ (Primary, Inner-CV)\nAcc: {dg_auto['Accuracy_Mean']*100:.2f}% | Saved: {dg_auto['Biopsy_Saved']*100:.1f}%\nStage-1 skip err: {dg_auto['Skipped_Err_Rate']*100:.2f}%",
        xy=(dg_auto["Biopsy_Rate"] * 100, dg_auto["Accuracy_Mean"] * 100),
        xytext=(10, 92.2),
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEE2E2", edgecolor=CORAL, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.5),
    )
    ax1.annotate(
        f"Pre-spec τ = 0.95\nAcc: {dg_95['Accuracy_Mean']*100:.2f}% | Saved: {dg_95['Biopsy_Saved']*100:.1f}%\nStage-1 skip err: {dg_95['Skipped_Err_Rate']*100:.2f}%",
        xy=(dg_95["Biopsy_Rate"] * 100, dg_95["Accuracy_Mean"] * 100),
        xytext=(55, 93.3),
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=LIGHT_GREEN, edgecolor=GREEN, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5),
    )

    ax1.set_xlabel("Patients Referred for Invasive Skin Biopsy (%)")
    ax1.set_ylabel("Classification Performance (%)")
    ax1.set_title("(a) Selective-Biopsy Trade-Off & Clinical Safety")
    ax1.set_xlim(-2, 104)
    ax1.set_ylim(87.0, 100.0)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel (b): Stage-1 Clinical Expert Reliability Diagram ---
    bins = [b for b in cal["bins"] if b["count"] > 0]
    mids = [(b["bin_low"] + b["bin_high"]) / 2.0 for b in bins]
    accs = [b["empirical_accuracy"] for b in bins]
    confs = [b["mean_confidence"] for b in bins]
    cnts = [b["count"] for b in bins]

    ax2.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.3, label="Perfect Calibration")
    ax2.bar(mids, accs, width=0.085, color=LIGHT_BLUE, edgecolor=BLUE, lw=1.2, alpha=0.85, label="Empirical Accuracy")
    ax2.plot(confs, accs, "-o", color=BLUE, lw=2.0, markersize=5.0)

    ax2.text(
        0.04,
        0.95,
        f"Stage-1 Clinical LogReg ($p_C$)\n"
        f"ECE (10 bins) = {cal['ece_10bin']:.4f} ({cal['ece_10bin']*100:.2f}%)\n"
        f"Brier Score    = {cal['brier_score']:.4f}\n"
        f"N = 1,830 OOF test evals",
        transform=ax2.transAxes,
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor=BLUE, lw=1.1),
    )
    ax2.set_xlim(0.25, 1.03)
    ax2.set_ylim(0.25, 1.03)
    ax2.set_xlabel("Stage-1 Predicted Confidence ($\\max_c\\, p_C$)")
    ax2.set_ylabel("Empirical Accuracy")
    ax2.set_title("(b) Stage-1 Probability Calibration")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig4_selective_biopsy_pareto")


def make_fig5_interpretability(pc_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    diseases = pc_df["Short_Name"].tolist()
    y_pos = np.arange(len(diseases))

    alpha = pc_df["Alpha_Clinical_Mean"].to_numpy() * 100
    alpha_std = pc_df["Alpha_Clinical_Std"].to_numpy() * 100
    beta = pc_df["Beta_Histo_Mean"].to_numpy() * 100

    ax1.barh(y_pos, alpha, color=BLUE, height=0.58, label=r"Clinical Trust Weight ($\alpha_c$)")
    ax1.barh(y_pos, beta, left=alpha, color=TEAL, height=0.58, label=r"Biopsy Trust Weight ($1 - \alpha_c$)")
    ax1.errorbar(alpha, y_pos, xerr=alpha_std, fmt="none", ecolor="white", elinewidth=1.6, capsize=3)
    ax1.axvline(50, color="white", ls="--", lw=1.2, alpha=0.8)

    for i, (a, b) in enumerate(zip(alpha, beta)):
        x_a = a * 0.42 if a < 18 else a / 2
        ax1.text(x_a, y_pos[i], f"{a:.1f}%", ha="center", va="center", color="white", fontsize=7.2 if a < 18 else 8.5, fontweight="bold")
        ax1.text(a + b / 2, y_pos[i], f"{b:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(diseases, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Learned Modality Trust Weight (%)")
    ax1.set_title(r"(a) Class-Specific Modality Weights ($\alpha_c$ vs. $1-\alpha_c$)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=8.5, frameon=False)

    bio_auto = pc_df["Biopsy_Rate_Auto"].to_numpy() * 100
    bio_95 = pc_df["Biopsy_Rate_tau95"].to_numpy() * 100
    h = 0.34

    ax2.barh(y_pos - h / 2, bio_auto, height=h, color=AMBER, label="Biopsy Rate at Auto-τ (Inner-CV)")
    ax2.barh(y_pos + h / 2, bio_95, height=h, color=CORAL, label="Biopsy Rate at Pre-spec τ = 0.95")

    for i, (ba, b95) in enumerate(zip(bio_auto, bio_95)):
        ax2.text(ba + 1.5, y_pos[i] - h / 2, f"{ba:.1f}%", va="center", fontsize=8.2, fontweight="bold", color="#92400E")
        ax2.text(b95 + 1.5, y_pos[i] + h / 2, f"{b95:.1f}%", va="center", fontsize=8.2, fontweight="bold", color=CORAL)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(diseases)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 116)
    ax2.set_xlabel("Patients Referred to Biopsy (%)")
    ax2.set_title("(b) Adaptive Per-Disease Biopsy Referral Rate")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=8.3, frameon=False)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig5_modality_weights_and_biopsy")


def make_fig6_confusion_matrices(bench_df: pd.DataFrame) -> None:
    cm_base = pd.read_csv(RESULTS_DIR / "cm_early_fusion_lrcv.csv", index_col=0)
    cm_dg = pd.read_csv(RESULTS_DIR / "cm_modified_logreg_auto.csv", index_col=0)

    base_acc = bench_df.loc[bench_df["Model"] == "Logistic Regression (CV-Tuned)", "Accuracy_Mean"].iloc[0] * 100
    dg_row = bench_df.loc[bench_df["Model"] == "Modified LogReg (Auto-tau)"].iloc[0]
    dg_acc = dg_row["Accuracy_Mean"] * 100
    dg_bio = dg_row["Biopsy_Rate"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    panels = [
        (axes[0], cm_base, f"(a) Standard Early-Fusion LogRegCV (100% Biopsy)\nAcc: {base_acc:.2f}% | Total Errors: {{}} / 1830"),
        (axes[1], cm_dg, f"(b) Modified LogReg (Auto-τ, {dg_bio:.1f}% Biopsy)\nAcc: {dg_acc:.2f}% | Total Errors: {{}} / 1830"),
    ]

    for ax, cm_df, title_fmt in panels:
        mat = cm_df.to_numpy(dtype=float)
        norm = mat / mat.sum(axis=1, keepdims=True) * 100.0
        total_err = int(mat.sum() - np.trace(mat))

        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        labels = list(cm_df.index)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(title_fmt.format(total_err), fontsize=10.2)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = int(mat[i, j])
                pct = norm[i, j]
                color = "white" if pct > 55 else (CORAL if (i != j and val > 0) else NAVY)
                fw = "bold" if (i == j or val > 0) else "normal"
                txt = f"{pct:.1f}%\n({val})" if val > 0 else "0"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.6, fontweight=fw)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig6_confusion_matrix")


def main() -> None:
    bench_df = pd.read_csv(RESULTS_DIR / "benchmark_results.csv")
    curve_df = pd.read_csv(RESULTS_DIR / "selective_biopsy_curve.csv")
    pc_df = pd.read_csv(RESULTS_DIR / "per_class_analysis.csv")
    with open(RESULTS_DIR / "stage1_calibration.json", "r", encoding="utf-8") as f:
        cal = json.load(f)

    make_fig1_architecture(bench_df)
    make_fig2_dataset_eda(pc_df, bench_df)
    make_fig3_benchmark(bench_df)
    make_fig4_pareto_and_calibration(curve_df, bench_df, cal)
    make_fig5_interpretability(pc_df)
    make_fig6_confusion_matrices(bench_df)
    print("All 6 updated publication-quality figures generated successfully.")


if __name__ == "__main__":
    main()
