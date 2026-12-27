"""
BW-LEXGLUE-EU-PRISM Master Evaluation & Conformal Risk Control Runner (OP-16 / OP-22B).
Evaluates 7 controlled systems + Fixed-0.50 ablation + Published ACL 2022 Table 2
across ALL 3 official European Legal & Regulatory Multi-Label LexGLUE suites
(ECtHR Task A: 1,000, ECtHR Task B: 1,000, EUR-LEX: 5,000 = 7,000 locked test docs):
  1. TFIDF-Linear (+ 32-feat Stateless EU Legal Lexicon)
  2. Legal-BERT (110M, Controlled)
  3. RoBERTa-base (125M, Controlled)
  4. BGE-base (109M, Controlled)
  5. Ablation-RawProbAvg (Uniform 3-Neural Probability Average @ 0.50)
  6. Ablation-NoLabelGraph (Stage-A Calibrated 4-Family Simplex Pool + Stage-C OOF Thresholds)
  7. BW-LEXGLUE-EU-PRISM (Stage-A + Stage-B 5-Fold Cross-Fitted Cross-Article Label-Graph
     Stacking + Stage-C OOF Per-Label Thresholds + Stage-D Multi-Label CRC)

Outputs:
  - results/preds/{suite}_final_eval_probs.npz  (compact deterministic replay caches)
  - results/lexglue_eu_prism_summary.json       (master structured metrics + stats + CRC)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.special import expit

from bw_lexglue_eu_primitives import (
    evaluate_full_multilabel,
    fit_and_eval_multilabel_crc,
    fit_cross_fitted_label_graph,
    fit_multilabel_temperature,
    fit_oof_multilabel_thresholds,
    fit_simplex_logit_weights,
    paired_multilabel_significance,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
CACHE_DIR = ROOT / "results" / "neural_cache"
PREDS_DIR = ROOT / "results" / "preds"
OUT_JSON = ROOT / "results" / "lexglue_eu_prism_summary.json"

SUITES: List[Tuple[str, str, int, bool]] = [
    ("ecthr_a", "ECtHR Task A (ECHR Violations, 10+1)", 10, True),
    ("ecthr_b", "ECtHR Task B (ECHR Allegations, 10+1)", 10, True),
    ("eurlex", "EUR-LEX (EU Legislation EuroVoc, 100)", 100, False),
]

BASE_MODELS = [
    ("tfidf_linear", "TFIDF-Linear"),
    ("legal_bert", "Legal-BERT"),
    ("roberta_base", "RoBERTa-base"),
    ("bge_base", "BGE-base"),
]

# Verbatim published ACL 2022 Medium (L=12, H=768, A=12) LexGLUE Leaderboard
# Source: Chalkidis et al. (ACL 2022) & coastalcph/lex-glue README.md
PUBLISHED_ACL2022: Dict[str, Dict[str, Tuple[float, float]]] = {
    "Published ACL 2022 Legal-BERT": {
        "ecthr_a": (0.700, 0.640),
        "ecthr_b": (0.804, 0.747),
        "eurlex": (0.721, 0.574),
    },
    "Published ACL 2022 BERT": {
        "ecthr_a": (0.712, 0.636),
        "ecthr_b": (0.797, 0.734),
        "eurlex": (0.714, 0.572),
    },
    "Published ACL 2022 Longformer": {
        "ecthr_a": (0.699, 0.647),
        "ecthr_b": (0.794, 0.717),
        "eurlex": (0.716, 0.577),
    },
    "Published ACL 2022 DeBERTa": {
        "ecthr_a": (0.700, 0.608),
        "ecthr_b": (0.788, 0.710),
        "eurlex": (0.721, 0.574),
    },
    "Published ACL 2022 CaseLaw-BERT": {
        "ecthr_a": (0.698, 0.629),
        "ecthr_b": (0.788, 0.703),
        "eurlex": (0.707, 0.566),
    },
    "Published ACL 2022 RoBERTa": {
        "ecthr_a": (0.692, 0.590),
        "ecthr_b": (0.773, 0.689),
        "eurlex": (0.719, 0.579),
    },
    "Published ACL 2022 RoBERTa-Large": {
        "ecthr_a": (0.738, 0.676),
        "ecthr_b": (0.798, 0.716),
        "eurlex": (0.679, 0.503),
    },
}


def load_val_test_labels(suite: str, num_labels: int) -> Tuple[np.ndarray, np.ndarray]:
    path = DATA_DIR / f"{suite}.jsonl"
    va_rows, te_rows = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            sp = obj["split"]
            if sp == "validation":
                va_rows.append(obj["label"])
            elif sp == "test":
                te_rows.append(obj["label"])

    def to_mat(rows: List[List[int]]) -> np.ndarray:
        Y = np.zeros((len(rows), num_labels), dtype=np.int32)
        for i, labs in enumerate(rows):
            for l in labs:
                if 0 <= int(l) < num_labels:
                    Y[i, int(l)] = 1
        return Y

    return to_mat(va_rows), to_mat(te_rows)


def run_all() -> None:
    t0 = time.time()
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "benchmark": "BW-LEXGLUE-EU-PRISM",
        "protocol": "ACL 2022 LexGLUE European Legal & Regulatory Multi-Label Sweep (ECtHR-A, ECtHR-B, EUR-LEX)",
        "total_locked_test_docs": 7000,
        "suites": {},
        "macro_leaderboard": {},
        "published_acl2022": {},
    }

    system_order = [
        "BW-LEXGLUE-EU-PRISM",
        "Ablation-NoLabelGraph",
        "Ablation-Fixed050",
        "Ablation-RawProbAvg",
        "Legal-BERT",
        "RoBERTa-base",
        "BGE-base",
        "TFIDF-Linear",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {
        s: {k: [] for k in ("micro_f1", "macro_f1", "ece", "brier", "nll", "f1_at_80", "aurc", "sample_f1")}
        for s in system_order
    }

    for suite, display_name, num_labels, append_none in SUITES:
        print(f"\n============================================================", flush=True)
        print(f"SUITE: {display_name} (C={num_labels}, append_none={append_none})", flush=True)
        print(f"============================================================", flush=True)
        Y_val, Y_test = load_val_test_labels(suite, num_labels)

        val_logits_map: Dict[str, np.ndarray] = {}
        test_logits_map: Dict[str, np.ndarray] = {}
        temps_map: Dict[str, float] = {}
        cal_val_list: List[np.ndarray] = []
        cal_test_list: List[np.ndarray] = []
        null_info: Dict[str, float] = {}

        for short_key, disp_key in BASE_MODELS:
            npz_path = CACHE_DIR / f"{suite}_{short_key}_logits.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing required logit cache: {npz_path}")
            d = np.load(npz_path)
            vl = d["val_logits"].astype(np.float64)
            tl = d["test_logits"].astype(np.float64)
            assert vl.shape == Y_val.shape, f"Shape mismatch {suite} {short_key} val"
            assert tl.shape == Y_test.shape, f"Shape mismatch {suite} {short_key} test"
            val_logits_map[disp_key] = vl
            test_logits_map[disp_key] = tl

            # Non-sharpening temperature T >= 1.0 fit strictly on validation
            t_m = fit_multilabel_temperature(Y_val, vl, t_min=1.0, t_max=5.0)
            temps_map[disp_key] = t_m
            cal_val_list.append(vl / t_m)
            cal_test_list.append(tl / t_m)

            if short_key == "tfidf_linear":
                null_info = {
                    "null_raw_micro_f1": float(d["null_raw_micro"][0]),
                    "null_raw_macro_f1": float(d["null_raw_macro"][0]),
                    "null_official_micro_f1": float(d["null_off_micro"][0]),
                    "null_official_macro_f1": float(d["null_off_macro"][0]),
                }

        # Stage A: Convex BCE simplex logit pooling over all 4 calibrated families
        weights, t_ens = fit_simplex_logit_weights(Y_val, cal_val_list)
        Z_val_s1 = sum(w * z for w, z in zip(weights, cal_val_list)) / t_ens
        Z_test_s1 = sum(w * z for w, z in zip(weights, cal_test_list)) / t_ens
        P_val_s1 = expit(Z_val_s1)
        P_test_s1 = expit(Z_test_s1)

        # Stage B (Core OP-22B Innovation): 5-fold cross-fitted validation-only
        # cross-article co-occurrence label-graph residual stacking
        reg_grid = (5.0, 15.0, 50.0, 150.0) if num_labels == 10 else (20.0, 80.0, 250.0, 800.0)
        lg_res = fit_cross_fitted_label_graph(
            Y_val, Z_val_s1, Z_test_s1, n_splits=5, reg_grid=reg_grid, seed=42
        )
        Z_val_s2_oof = lg_res["Z_val_oof"]
        Z_test_s2 = lg_res["Z_test"]
        P_val_s2_oof = expit(Z_val_s2_oof)
        P_test_s2 = expit(Z_test_s2)

        print(
            f"  [Stage A] weights={{ {', '.join(f'{k}:{w:.3f}' for (_, k), w in zip(BASE_MODELS, weights))} }}, "
            f"T_ens={t_ens:.3f}, temps={{ {', '.join(f'{k}:{v:.2f}' for k, v in temps_map.items())} }}",
            flush=True,
        )
        print(
            f"  [Stage B Label-Graph] best_reg={lg_res['best_reg']}, alpha={lg_res['best_alpha']:.3f}, "
            f"T_post={lg_res['t_post']:.3f}, val_bce: {lg_res['stage1_val_bce']:.5f} -> {lg_res['stage2_oof_bce']:.5f}, "
            f"||W||_F={lg_res['W_frobenius']:.3f}",
            flush=True,
        )

        # Stage C: Strictly OOF Validation Per-Label Threshold Tuning
        min_pos = 15 if num_labels == 100 else 10
        thr_prism, glob_prism = fit_oof_multilabel_thresholds(
            Y_val, P_val_s2_oof, append_none_class=append_none, min_pos_for_custom=min_pos, macro_weight=0.40
        )
        thr_nolg, glob_nolg = fit_oof_multilabel_thresholds(
            Y_val, P_val_s1, append_none_class=append_none, min_pos_for_custom=min_pos, macro_weight=0.40
        )
        print(
            f"  [Stage C Thresholds] PRISM glob={glob_prism:.2f} (range {thr_prism.min():.2f}..{thr_prism.max():.2f}), "
            f"NoLG glob={glob_nolg:.2f}",
            flush=True,
        )

        # Evaluate all 8 arms cleanly on locked official test
        probs_test_map: Dict[str, np.ndarray] = {
            "TFIDF-Linear": expit(test_logits_map["TFIDF-Linear"]),
            "Legal-BERT": expit(test_logits_map["Legal-BERT"]),
            "RoBERTa-base": expit(test_logits_map["RoBERTa-base"]),
            "BGE-base": expit(test_logits_map["BGE-base"]),
            "Ablation-RawProbAvg": (
                expit(test_logits_map["Legal-BERT"])
                + expit(test_logits_map["RoBERTa-base"])
                + expit(test_logits_map["BGE-base"])
            ) / 3.0,
            "Ablation-NoLabelGraph": P_test_s1,
            "Ablation-Fixed050": P_test_s2,
            "BW-LEXGLUE-EU-PRISM": P_test_s2,
        }
        probs_val_map: Dict[str, np.ndarray] = {
            "Legal-BERT": expit(val_logits_map["Legal-BERT"]),
            "Ablation-RawProbAvg": (
                expit(val_logits_map["Legal-BERT"])
                + expit(val_logits_map["RoBERTa-base"])
                + expit(val_logits_map["BGE-base"])
            ) / 3.0,
            "BW-LEXGLUE-EU-PRISM": P_val_s2_oof,
        }
        thr_map: Dict[str, Any] = {
            "TFIDF-Linear": 0.50,
            "Legal-BERT": 0.50,
            "RoBERTa-base": 0.50,
            "BGE-base": 0.50,
            "Ablation-RawProbAvg": 0.50,
            "Ablation-NoLabelGraph": thr_nolg,
            "Ablation-Fixed050": 0.50,
            "BW-LEXGLUE-EU-PRISM": thr_prism,
        }

        suite_metrics: Dict[str, Dict[str, float]] = {}
        ypred_test_map: Dict[str, np.ndarray] = {}
        for sys_name in system_order:
            p_te = probs_test_map[sys_name]
            th = thr_map[sys_name]
            m = evaluate_full_multilabel(Y_test, p_te, th, append_none_class=append_none)
            suite_metrics[sys_name] = m
            ypred_test_map[sys_name] = (p_te >= np.asarray(th, dtype=np.float64)).astype(np.int32)
            for k in agg[sys_name]:
                agg[sys_name][k].append(m[k])
            print(
                f"  {sys_name:22s} | Mic={m['micro_f1']:.4f} Mac={m['macro_f1']:.4f} "
                f"ECE={m['ece']:.5f} Brier={m['brier']:.5f} F1@80={m['f1_at_80']:.4f} AURC={m['aurc']:.5f}",
                flush=True,
            )

        # Paired Significance: BW-LEXGLUE-EU-PRISM vs every rival
        sig_map: Dict[str, Any] = {}
        for rival in system_order[1:]:
            sig = paired_multilabel_significance(
                Y_test, ypred_test_map["BW-LEXGLUE-EU-PRISM"], ypred_test_map[rival],
                append_none_class=append_none, n_boot=2000, seed=42
            )
            sig_map[rival] = sig
            print(
                f"  [Sig vs {rival:21s}] {sig['wins']}W-{sig['losses']}L-{sig['ties']}T "
                f"p_McN={sig['p_mcnemar_sample_f1']:.3e} p_Mic={sig['p_boot_micro']:.4f} p_Mac={sig['p_boot_macro']:.4f}",
                flush=True,
            )

        # Stage D: Multi-Label Conformal Risk Control (CRC, Angelopoulos et al. ICLR 2024)
        crc_res: Dict[str, Any] = {}
        for alpha_tag, alpha_val in [("alpha_010", 0.10), ("alpha_005", 0.05)]:
            crc_prism = fit_and_eval_multilabel_crc(Y_val, probs_val_map["BW-LEXGLUE-EU-PRISM"], Y_test, probs_test_map["BW-LEXGLUE-EU-PRISM"], alpha=alpha_val)
            crc_lb = fit_and_eval_multilabel_crc(Y_val, probs_val_map["Legal-BERT"], Y_test, probs_test_map["Legal-BERT"], alpha=alpha_val)
            crc_raw = fit_and_eval_multilabel_crc(Y_val, probs_val_map["Ablation-RawProbAvg"], Y_test, probs_test_map["Ablation-RawProbAvg"], alpha=alpha_val)
            set_red_pct = 100.0 * (crc_lb["mean_set_size"] - crc_prism["mean_set_size"]) / max(crc_lb["mean_set_size"], 1e-9)
            crc_res[alpha_tag] = {
                "prism": crc_prism,
                "legal_bert": crc_lb,
                "raw_prob_avg": crc_raw,
                "set_size_reduction_vs_lb_pct": float(set_red_pct),
            }
            print(
                f"  [CRC alpha={alpha_val:.2f}] PRISM: FNR={crc_prism['test_fnr']:.4f} (Rec={crc_prism['test_recall']:.4f}) "
                f"|C|={crc_prism['mean_set_size']:.2f}/{num_labels} (thr={crc_prism['threshold']:.4f}) | "
                f"LB: FNR={crc_lb['test_fnr']:.4f} |C|={crc_lb['mean_set_size']:.2f} "
                f"(size_red={set_red_pct:+.1f}%)",
                flush=True,
            )

        # Persist compact deterministic replay .npz (float32 probabilities + thresholds + Y)
        npz_out = PREDS_DIR / f"{suite}_final_eval_probs.npz"
        np.savez_compressed(
            npz_out,
            Y_val=Y_val.astype(np.int8),
            Y_test=Y_test.astype(np.int8),
            prism_val_probs=P_val_s2_oof.astype(np.float32),
            prism_test_probs=P_test_s2.astype(np.float32),
            prism_thresholds=thr_prism.astype(np.float32),
            nolg_test_probs=P_test_s1.astype(np.float32),
            nolg_thresholds=thr_nolg.astype(np.float32),
            raw_avg_val_probs=probs_val_map["Ablation-RawProbAvg"].astype(np.float32),
            raw_avg_test_probs=probs_test_map["Ablation-RawProbAvg"].astype(np.float32),
            legal_bert_val_probs=probs_val_map["Legal-BERT"].astype(np.float32),
            legal_bert_test_probs=probs_test_map["Legal-BERT"].astype(np.float32),
            roberta_test_probs=probs_test_map["RoBERTa-base"].astype(np.float32),
            bge_test_probs=probs_test_map["BGE-base"].astype(np.float32),
            tfidf_test_probs=probs_test_map["TFIDF-Linear"].astype(np.float32),
        )

        summary["suites"][suite] = {
            "display_name": display_name,
            "n_val": int(len(Y_val)),
            "n_test": int(len(Y_test)),
            "num_labels": num_labels,
            "append_none_class": append_none,
            "stage_a": {
                "temperatures": {k: round(v, 5) for k, v in temps_map.items()},
                "simplex_weights": {k: round(float(w), 5) for (_, k), w in zip(BASE_MODELS, weights)},
                "t_ens": round(float(t_ens), 5),
            },
            "stage_b_label_graph": {
                "best_reg": lg_res["best_reg"],
                "best_alpha": round(float(lg_res["best_alpha"]), 5),
                "t_post": round(float(lg_res["t_post"]), 5),
                "stage1_val_bce": round(float(lg_res["stage1_val_bce"]), 6),
                "stage2_oof_bce": round(float(lg_res["stage2_oof_bce"]), 6),
                "W_frobenius": round(float(lg_res["W_frobenius"]), 5),
                "top_edges": lg_res["top_edges"],
            },
            "stage_c_thresholds": {
                "prism_global_thr": round(float(glob_prism), 4),
                "prism_thr_min": round(float(thr_prism.min()), 4),
                "prism_thr_max": round(float(thr_prism.max()), 4),
                "nolg_global_thr": round(float(glob_nolg), 4),
            },
            "metrics": suite_metrics,
            "significance_vs_prism": sig_map,
            "conformal_risk_control": crc_res,
            "shuffled_label_null": null_info,
        }

    # Three-suite equal-weighted macro leaderboard
    print("\n================ 3-SUITE MACRO LEADERBOARD (7,000 LOCKED EU LEGAL DOCS) ================", flush=True)
    for sys_name in system_order:
        row = {k: float(np.mean(vals)) for k, vals in agg[sys_name].items()}
        summary["macro_leaderboard"][sys_name] = row
        print(
            f"  {sys_name:22s} | Mic={row['micro_f1']:.4f} Mac={row['macro_f1']:.4f} "
            f"ECE={row['ece']:.5f} Brier={row['brier']:.5f} F1@80={row['f1_at_80']:.4f} AURC={row['aurc']:.5f}",
            flush=True,
        )

    for pub_name, scores in PUBLISHED_ACL2022.items():
        m_mic = float(np.mean([scores[s][0] for s, _, _, _ in SUITES]))
        m_mac = float(np.mean([scores[s][1] for s, _, _, _ in SUITES]))
        summary["published_acl2022"][pub_name] = {
            "per_suite": {s: {"micro_f1": scores[s][0], "macro_f1": scores[s][1]} for s, _, _, _ in SUITES},
            "mean_micro_f1": m_mic,
            "mean_macro_f1": m_mac,
        }
        print(f"  {pub_name:34s} | Mean Mic={m_mic:.4f} Mean Mac={m_mac:.4f}", flush=True)

    summary["elapsed_secs"] = round(time.time() - t0, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON} ({OUT_JSON.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    run_all()
