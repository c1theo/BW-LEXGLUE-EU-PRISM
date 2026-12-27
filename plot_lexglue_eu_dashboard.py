"""
Generate 300-DPI 3-panel publication-grade visual dashboard for BW-LEXGLUE-EU-PRISM.
Strictly zero em/en dashes, clean layout, generous headroom, no overlapping text.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results" / "lexglue_eu_prism_summary.json"
OUT_PNG = ROOT / "results" / "lexglue_eu_prism_dashboard.png"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    suites_meta = [
        ("ecthr_a", "ECtHR Task A\n(Violations, 10+1)"),
        ("ecthr_b", "ECtHR Task B\n(Allegations, 10+1)"),
        ("eurlex", "EUR-LEX\n(EuroVoc, 100)"),
    ]
    pub_best_macro = {
        "ecthr_a": 64.7,  # Longformer ACL 2022
        "ecthr_b": 74.7,  # Legal-BERT ACL 2022
        "eurlex": 57.9,   # RoBERTa ACL 2022
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Official ACL 2022 Macro-F1 per Suite vs Published Best
    # ------------------------------------------------------------------
    ax = axes[0]
    models_a = [
        ("TFIDF-Linear", "#95A5A6"),
        ("Legal-BERT", "#E67E22"),
        ("RoBERTa-base", "#5DADE2"),
        ("BGE-base", "#AF7AC5"),
        ("Ablation-RawProbAvg", "#7F8C8D"),
        ("Ablation-NoLabelGraph", "#2E86C1"),
        ("BW-LEXGLUE-EU-PRISM", "#0B3954"),
    ]
    x = np.arange(len(suites_meta))
    w = 0.115
    offsets = (np.arange(len(models_a)) - (len(models_a) - 1) / 2.0) * w

    for idx, (m_name, col) in enumerate(models_a):
        vals = [100.0 * data["suites"][s]["metrics"][m_name]["macro_f1"] for s, _ in suites_meta]
        bars = ax.bar(x + offsets[idx], vals, width=w * 0.92, label=m_name, color=col, edgecolor="white", linewidth=0.4)
        if m_name == "BW-LEXGLUE-EU-PRISM":
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v - 3.8,
                    f"{v:.1f}",
                    ha="center",
                    va="top",
                    fontsize=7.6,
                    fontweight="bold",
                    color="white",
                    rotation=90,
                )

    for i, (s, _) in enumerate(suites_meta):
        pub_v = pub_best_macro[s]
        ax.plot(
            [i - 0.43, i + 0.43],
            [pub_v, pub_v],
            linestyle="--",
            color="#C0392B",
            linewidth=1.5,
            label="Published ACL 2022 Best (Med)" if i == 0 else None,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in suites_meta], fontsize=9.0)
    ax.set_ylabel("Official Macro-F1 (%)", fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_title("A. Official LexGLUE EU Macro-F1 (Locked Test)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: 3-Suite Mean ECE (x100) and Mean AURC (x100, Lower=Better)
    # ------------------------------------------------------------------
    ax = axes[1]
    models_b = [
        ("TFIDF-Linear", "TFIDF\nLinear"),
        ("Legal-BERT", "Legal-\nBERT"),
        ("RoBERTa-base", "RoBERTa\nbase"),
        ("BGE-base", "BGE\nbase"),
        ("Ablation-RawProbAvg", "RawAvg\n(Abl.)"),
        ("Ablation-NoLabelGraph", "NoGraph\n(Abl.)"),
        ("BW-LEXGLUE-EU-PRISM", "BW-EU\nPRISM"),
    ]
    xb = np.arange(len(models_b))
    bw = 0.36
    ece_vals = [100.0 * data["macro_leaderboard"][m]["ece"] for m, _ in models_b]
    aurc_vals = [100.0 * data["macro_leaderboard"][m]["aurc"] for m, _ in models_b]

    ece_colors = ["#B0BEC5"] * (len(models_b) - 1) + ["#1B998B"]
    aurc_colors = ["#F5CBA7"] * (len(models_b) - 1) + ["#0B3954"]

    b1 = ax.bar(xb - bw / 2, ece_vals, width=bw, color=ece_colors, edgecolor="white", label="Mean ECE (x100, Lower=Better)")
    b2 = ax.bar(xb + bw / 2, aurc_vals, width=bw, color=aurc_colors, edgecolor="white", label="Mean AURC (x100, Lower=Better)")

    ymax_b = max(max(ece_vals), max(aurc_vals)) * 1.28
    for i, (bar, v) in enumerate(zip(b1, ece_vals)):
        fw = "bold" if i == len(models_b) - 1 else "normal"
        ax.text(bar.get_x() + bar.get_width() / 2, v + ymax_b * 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight=fw, color="#145A32" if i == len(models_b) - 1 else "#444444")
    for i, (bar, v) in enumerate(zip(b2, aurc_vals)):
        fw = "bold" if i == len(models_b) - 1 else "normal"
        ax.text(bar.get_x() + bar.get_width() / 2, v + ymax_b * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight=fw, color="#0B3954" if i == len(models_b) - 1 else "#555555")

    ax.set_xticks(xb)
    ax.set_xticklabels([short for _, short in models_b], fontsize=8.3)
    ax.set_ylabel("Calibration Error / Selective Risk (x100)", fontweight="bold")
    ax.set_ylim(0, ymax_b)
    ax.set_title("B. 3-Suite Calibration (ECE) & Risk (AURC)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Multi-Label Conformal Risk Control (alpha=0.10, FNR <= 10%)
    #          % of Label Space Flagged for Review (Lower = Tighter Triage)
    # ------------------------------------------------------------------
    ax = axes[2]
    yc = np.arange(len(suites_meta))
    h = 0.34
    prism_pct = []
    lb_pct = []
    prism_labels = []
    lb_labels = []
    for s, _ in suites_meta:
        c_dim = data["suites"][s]["num_labels"]
        cp = data["suites"][s]["conformal_risk_control"]["alpha_010"]["prism"]
        cl = data["suites"][s]["conformal_risk_control"]["alpha_010"]["legal_bert"]
        pp = 100.0 * cp["mean_set_size"] / c_dim
        lp = 100.0 * cl["mean_set_size"] / c_dim
        prism_pct.append(pp)
        lb_pct.append(lp)
        prism_labels.append(f"|C|={cp['mean_set_size']:.2f}/{c_dim} (FNR {100*cp['test_fnr']:.1f}%)")
        lb_labels.append(f"|C|={cl['mean_set_size']:.2f}/{c_dim} (FNR {100*cl['test_fnr']:.1f}%)")

    ax.barh(yc + h / 2, prism_pct, height=h, color="#1B998B", edgecolor="white", label="BW-LEXGLUE-EU-PRISM CRC (Lower = Tighter)")
    ax.barh(yc - h / 2, lb_pct, height=h, color="#E67E22", edgecolor="white", label="Legal-BERT CRC (Controlled)")

    xmax_c = max(max(prism_pct), max(lb_pct)) * 1.65
    for i in range(len(suites_meta)):
        ax.text(prism_pct[i] + xmax_c * 0.015, yc[i] + h / 2, prism_labels[i], va="center", ha="left", fontsize=8.0, fontweight="bold", color="#0E6251")
        ax.text(lb_pct[i] + xmax_c * 0.015, yc[i] - h / 2, lb_labels[i], va="center", ha="left", fontsize=8.0, color="#A04000")

    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in suites_meta], fontsize=8.8)
    ax.set_xlabel("Candidate Labels Flagged (% of Label Space, Lower=Better)", fontweight="bold")
    ax.set_xlim(0, 56.0)
    ax.set_ylim(-0.55, 2.82)
    ax.set_title("C. Conformal Risk Control (alpha=0.10, FNR<=10%)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95)

    fig.suptitle(
        "BW-LEXGLUE-EU-PRISM: European Human Rights & EU Legislative Multi-Label AI + Conformal Risk Control (7,000 Locked Docs)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG} ({OUT_PNG.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
