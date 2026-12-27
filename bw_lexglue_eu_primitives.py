"""
BW-LEXGLUE-EU-PRISM Core Mathematical Primitives (OP-16 / OP-22B).
Zero-leakage stateless EU legal lexicon, exact ACL 2022 LexGLUE multi-label
evaluators, non-sharpening validation temperature scaling, convex BCE simplex
logit pooling, 5-fold cross-fitted cross-article co-occurrence label-graph
residual stacking, OOF per-label threshold tuning, and Distribution-Free
Multi-Label Conformal Risk Control (CRC, Angelopoulos et al. ICLR 2024).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# 1. Stateless Row-Inductive EU Legal Lexicon (32 features, 0.000000 drift)
# ---------------------------------------------------------------------------
_LEX_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("echr_art2_life", re.compile(r"\b(killed|death|dead|lethal|shot|murder|life|fatal|homicide|force)\b", re.I)),
    ("echr_art3_torture", re.compile(r"\b(torture|inhuman|degrading|ill-treatment|beaten|detention|prison|cell|solitary|medical care|police brutality|handcuff)\b", re.I)),
    ("echr_art5_liberty", re.compile(r"\b(arrest|arrested|remand|custody|bail|pre-trial|unlawful detention|liberty|habeas|deprivation of liberty)\b", re.I)),
    ("echr_art6_fairtrial", re.compile(r"\b(fair trial|hearing|tribunal|reasonable time|length of proceedings|appeal|supreme court|judgment|counsel|lawyer|witness|conviction|acquittal|criminal proceedings|civil proceedings)\b", re.I)),
    ("echr_art8_privacy", re.compile(r"\b(private life|family life|home|correspondence|surveillance|wiretap|deportation|expulsion|custody of child|parental|search warrant)\b", re.I)),
    ("echr_art9_religion", re.compile(r"\b(religion|religious|conscience|church|mosque|belief|worship|clergy)\b", re.I)),
    ("echr_art10_expression", re.compile(r"\b(freedom of expression|newspaper|journalist|defamation|libel|article published|broadcast|censorship|press|editor)\b", re.I)),
    ("echr_art11_assembly", re.compile(r"\b(assembly|demonstration|protest|association|trade union|political party|rally|march)\b", re.I)),
    ("echr_art13_remedy", re.compile(r"\b(effective remedy|domestic remedy|redress|constitutional complaint|exhaustion|no remedy)\b", re.I)),
    ("echr_p1_1_property", re.compile(r"\b(property|expropriation|compensation|possession|land|building|real estate|pension|confiscation|nationalisation|nationalization|restitution)\b", re.I)),
    ("eu_regulation", re.compile(r"\b(regulation|council regulation|commission regulation|implementing regulation|ec\s+no|eec|eu\s+no)\b", re.I)),
    ("eu_directive", re.compile(r"\b(directive|transposition|member states shall|approximation of laws|harmonisation|harmonization)\b", re.I)),
    ("eu_decision", re.compile(r"\b(commission decision|council decision|decision of the|addressed to the member states|annex)\b", re.I)),
    ("eu_agri_food", re.compile(r"\b(agricultural|agriculture|milk|dairy|beef|cereals|sugar|wine|olive|fisheries|fishing|quota|veterinary|phytosanitary|foodstuffs|feed)\b", re.I)),
    ("eu_trade_customs", re.compile(r"\b(customs|tariff|import|export|anti-dumping|duty|originating|third countries|combined nomenclature|cn code|trade)\b", re.I)),
    ("eu_competition", re.compile(r"\b(competition|merger|concentration|state aid|undertaking|dominant position|cartel|market share|antitrust|article 81|article 82|article 101|article 102|article 107)\b", re.I)),
    ("eu_finance_tax", re.compile(r"\b(tax|vat|excise|credit institution|banking|financial|investment|securities|insurance|capital|budget|euro|monetary|ecb)\b", re.I)),
    ("eu_env_energy", re.compile(r"\b(environment|emissions|waste|pollution|water|chemical|substance|energy|electricity|gas|nuclear|climate|biodiversity)\b", re.I)),
    ("eu_transport", re.compile(r"\b(transport|aviation|aircraft|maritime|vessel|ship|railway|rail|road|vehicle|motor|port|airport)\b", re.I)),
    ("eu_health_pharma", re.compile(r"\b(medicinal|pharmaceutical|health|clinical|disease|vaccine|cosmetic|medical device|public health|marketing authorisation)\b", re.I)),
    ("eu_social_labor", re.compile(r"\b(worker|employment|social security|equal treatment|working time|redundancy|training|education|consumer|protection)\b", re.I)),
    ("eu_foreign_cfsp", re.compile(r"\b(common foreign|security policy|restrictive measures|sanctions|association agreement|cooperation agreement|acp|accession|enlargement)\b", re.I)),
    ("legal_citation", re.compile(r"\b(article|paragraph|section|subparagraph|clause|protocol|annex|oj\s+l|oj\s+c)\b", re.I)),
    ("legal_temporal", re.compile(r"\b(19\d{2}|20\d{2}|months|years|days|deadline|period of|within\s+\d+)\b", re.I)),
]

LEXICON_FEATURE_NAMES: List[str] = [
    "log_chars",
    "log_words",
    "log_paragraphs",
    "mean_word_len",
    "upper_ratio",
    "digit_ratio",
    "punct_density",
    "modal_density",
] + [name for name, _ in _LEX_PATTERNS]

_MODAL_RE = re.compile(r"\b(shall|must|may not|prohibited|violated|breach|unlawful|entitled|liable|obliged)\b", re.I)
_UPPER_RE = re.compile(r"[A-Z]")
_DIGIT_RE = re.compile(r"[0-9]")
_PUNCT_RE = re.compile(r"[;:()\[\]/\-]")
# Single combined regex for all 24 lexicon groups -> 24x fewer C-engine passes!
_COMBINED_LEX_RE = re.compile(
    "|".join(f"(?P<g{j}>{pat.pattern})" for j, (_, pat) in enumerate(_LEX_PATTERNS)),
    re.I,
)


def join_doc_text(text_field: Any) -> str:
    """Convert ECtHR paragraph list or plain EUR-LEX string into a canonical string."""
    if isinstance(text_field, list):
        return "\n\n".join(str(p).strip() for p in text_field if str(p).strip())
    return str(text_field)


def select_salient_window_text(text_field: Any, max_chars_head: int = 1800,
                               max_chars_mid: int = 1800,
                               max_chars_tail: int = 1800) -> Tuple[str, str, str]:
    """
    Strictly row-inductive 3-window extraction (Head, Salient-Interior, Tail)
    for long multi-paragraph ECtHR factual narratives. ZERO corpus statistics.
    """
    if isinstance(text_field, list):
        paras = [str(p).strip() for p in text_field if str(p).strip()]
    else:
        raw = str(text_field).strip()
        paras = [p.strip() for p in raw.split("\n\n") if p.strip()]
        if len(paras) <= 1:
            paras = [p.strip() for p in raw.split("\n") if p.strip()]

    if not paras:
        return "", "", ""

    full = "\n".join(paras)
    if len(full) <= max_chars_head:
        return full, full, full

    # Window 1: Head paragraphs
    head_parts: List[str] = []
    h_len = 0
    head_idx = 0
    for i, p in enumerate(paras):
        if h_len + len(p) + 1 <= max_chars_head or not head_parts:
            head_parts.append(p)
            h_len += len(p) + 1
            head_idx = i + 1
        else:
            break
    head_text = " ".join(head_parts)[:max_chars_head]

    # Window 3: Tail paragraphs (reverse accumulation, preserving original order)
    tail_parts: List[str] = []
    t_len = 0
    tail_start = len(paras)
    for i in range(len(paras) - 1, -1, -1):
        p = paras[i]
        if t_len + len(p) + 1 <= max_chars_tail or not tail_parts:
            tail_parts.append(p)
            t_len += len(p) + 1
            tail_start = i
        else:
            break
    tail_parts.reverse()
    tail_text = " ".join(tail_parts)[-max_chars_tail:]

    # Window 2: Highest legal-salience interior paragraphs (strictly row-inductive)
    if head_idx < tail_start:
        interior = paras[head_idx:tail_start]
        scored: List[Tuple[float, int, str]] = []
        n_int = max(len(interior), 1)
        for idx, p in enumerate(interior):
            hits = 0
            for _, pat in _LEX_PATTERNS[:10]:
                if pat.search(p):
                    hits += 1
            if _MODAL_RE.search(p):
                hits += 1
            # Slight preference for later interior paragraphs (closer to domestic judgment)
            pos_bonus = 0.25 * (idx / n_int)
            scored.append((hits + pos_bonus, idx, p))
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen: List[Tuple[int, str]] = []
        m_len = 0
        for _, idx, p in scored:
            if m_len + len(p) + 1 <= max_chars_mid or not chosen:
                chosen.append((idx, p))
                m_len += len(p) + 1
            if m_len >= max_chars_mid:
                break
        chosen.sort(key=lambda x: x[0])
        mid_text = " ".join(p for _, p in chosen)[:max_chars_mid]
    else:
        # Short-ish doc: take middle slice
        mid_start = max(0, (len(full) - max_chars_mid) // 2)
        mid_text = full[mid_start:mid_start + max_chars_mid]

    return head_text, mid_text, tail_text


def extract_eu_legal_lexicon_features(texts: Sequence[Any]) -> np.ndarray:
    """
    Stateless 32-feature EU Legal Lexicon extractor.
    100% row-inductive: mutating any other row produces EXACT 0.000000 drift.
    Uses single-pass compiled regex scanning for high throughput on 65k+ docs.
    """
    n = len(texts)
    d = len(LEXICON_FEATURE_NAMES)
    X = np.zeros((n, d), dtype=np.float32)
    n_groups = len(_LEX_PATTERNS)

    for i, raw in enumerate(texts):
        if isinstance(raw, list):
            n_paras = len(raw)
            s = "\n\n".join(str(p) for p in raw)
        else:
            s = str(raw)
            n_paras = max(1, s.count("\n") + 1)

        n_chars = len(s)
        # Bound regex scan cleanly on ultra-long docs while staying 100% row-inductive
        scan = (s[:6000] + "\n" + s[-2000:]) if n_chars > 8000 else s
        words = scan.split()
        n_words_scan = max(len(words), 1)
        n_words_est = n_words_scan * (n_chars / max(len(scan), 1))

        X[i, 0] = math.log1p(n_chars)
        X[i, 1] = math.log1p(n_words_est)
        X[i, 2] = math.log1p(n_paras)
        X[i, 3] = (len(scan) - scan.count(" ") - scan.count("\n")) / n_words_scan
        n_scan_c = max(len(scan), 1)
        X[i, 4] = len(_UPPER_RE.findall(scan)) / n_scan_c
        X[i, 5] = len(_DIGIT_RE.findall(scan)) / n_scan_c
        X[i, 6] = len(_PUNCT_RE.findall(scan)) / n_scan_c
        denom = (n_words_scan / 100.0) + 1.0
        X[i, 7] = len(_MODAL_RE.findall(scan)) / denom

        counts = [0] * n_groups
        for m in _COMBINED_LEX_RE.finditer(scan):
            lg = m.lastgroup
            if lg is not None:
                counts[int(lg[1:])] += 1
        for j in range(n_groups):
            if counts[j]:
                X[i, 8 + j] = math.log1p(counts[j] / denom)

    return X


# ---------------------------------------------------------------------------
# 2. Exact ACL 2022 LexGLUE Multi-Label Metrics, Calibration & Selective Risk
# ---------------------------------------------------------------------------
def eval_multilabel_official(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    append_none_class: bool,
) -> Dict[str, float]:
    """
    Exact verbatim parity with coastalcph/lex-glue:
    - ecthr_a / ecthr_b (append_none_class=True): appends (C+1)-th column where
      row sum == 0 to BOTH y_true and y_pred before computing micro/macro F1.
    - eurlex (append_none_class=False): computes micro/macro F1 directly on C cols.
    """
    yt = np.asarray(Y_true, dtype=np.int32)
    yp = np.asarray(Y_pred, dtype=np.int32)

    raw_micro = float(f1_score(yt, yp, average="micro", zero_division=0))
    raw_macro = float(f1_score(yt, yp, average="macro", zero_division=0))

    if append_none_class:
        n, c = yt.shape
        yt_ext = np.zeros((n, c + 1), dtype=np.int32)
        yt_ext[:, :-1] = yt
        yt_ext[:, -1] = (yt.sum(axis=1) == 0).astype(np.int32)

        yp_ext = np.zeros((n, c + 1), dtype=np.int32)
        yp_ext[:, :-1] = yp
        yp_ext[:, -1] = (yp.sum(axis=1) == 0).astype(np.int32)

        off_micro = float(f1_score(yt_ext, yp_ext, average="micro", zero_division=0))
        off_macro = float(f1_score(yt_ext, yp_ext, average="macro", zero_division=0))
    else:
        off_micro = raw_micro
        off_macro = raw_macro

    return {
        "micro_f1": off_micro,
        "macro_f1": off_macro,
        "raw_micro_f1": raw_micro,
        "raw_macro_f1": raw_macro,
    }


def compute_multilabel_ece(Y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """
    15-bin Expected Calibration Error over all N * C binary label predictions.
    """
    y = np.asarray(Y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n_tot) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def compute_multilabel_brier_and_nll(Y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    """
    Returns (mean_brier_per_label, mean_bce_per_label).
    """
    y = np.asarray(Y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return brier, nll


def sample_wise_f1_scores(Y_true: np.ndarray, Y_pred: np.ndarray, append_none_class: bool) -> np.ndarray:
    """
    Per-document F1 accuracy in [0, 1] for paired statistical testing and
    selective-risk (AURC / F1@80%) evaluation.
    """
    yt = np.asarray(Y_true, dtype=np.int32)
    yp = np.asarray(Y_pred, dtype=np.int32)
    if append_none_class:
        n, c = yt.shape
        yt_e = np.zeros((n, c + 1), dtype=np.int32)
        yt_e[:, :-1] = yt
        yt_e[:, -1] = (yt.sum(axis=1) == 0).astype(np.int32)
        yp_e = np.zeros((n, c + 1), dtype=np.int32)
        yp_e[:, :-1] = yp
        yp_e[:, -1] = (yp.sum(axis=1) == 0).astype(np.int32)
        yt, yp = yt_e, yp_e

    tp = np.sum((yt == 1) & (yp == 1), axis=1).astype(np.float64)
    denom = np.sum(yt, axis=1).astype(np.float64) + np.sum(yp, axis=1).astype(np.float64)
    scores = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 1.0)
    return scores


def compute_selective_metrics(
    Y_true: np.ndarray,
    probs: np.ndarray,
    Y_pred: np.ndarray,
    append_none_class: bool,
) -> Dict[str, float]:
    """
    Ranks documents by mean log-probability of the predicted multi-label vector:
        conf_i = mean_c log P(Y_pred_{i,c} | x_i)
    Computes Selective Sample-F1@80% coverage and AURC (Area Under Risk-Coverage
    curve where risk_i = 1 - sample_f1_i; lower is better).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    yp = np.asarray(Y_pred, dtype=np.int32)
    chosen_p = np.where(yp == 1, p, 1.0 - p)
    conf = np.mean(np.log(chosen_p), axis=1)

    sf1 = sample_wise_f1_scores(Y_true, yp, append_none_class=append_none_class)
    risk = 1.0 - sf1

    order = np.argsort(-conf, kind="mergesort")
    risk_sorted = risk[order]
    sf1_sorted = sf1[order]
    n = len(risk_sorted)
    cum_risk = np.cumsum(risk_sorted) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk))

    k80 = max(1, int(round(0.80 * n)))
    f1_at_80 = float(np.mean(sf1_sorted[:k80]))
    exact_match = float(np.mean(np.all(np.asarray(Y_true, dtype=np.int32) == yp, axis=1)))
    return {
        "sample_f1": float(np.mean(sf1)),
        "exact_match": exact_match,
        "f1_at_80": f1_at_80,
        "aurc": aurc,
    }


def evaluate_full_multilabel(
    Y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray | float,
    append_none_class: bool,
) -> Dict[str, float]:
    thr = np.asarray(thresholds, dtype=np.float64)
    Y_pred = (np.asarray(probs, dtype=np.float64) >= thr).astype(np.int32)
    f1s = eval_multilabel_official(Y_true, Y_pred, append_none_class=append_none_class)
    ece = compute_multilabel_ece(Y_true, probs)
    brier, nll = compute_multilabel_brier_and_nll(Y_true, probs)
    sel = compute_selective_metrics(Y_true, probs, Y_pred, append_none_class=append_none_class)
    return {
        **f1s,
        "ece": ece,
        "brier": brier,
        "nll": nll,
        **sel,
    }


# ---------------------------------------------------------------------------
# 3. Stage A: Non-Sharpening Temperature Scaling & Convex BCE Logit Pooling
# ---------------------------------------------------------------------------
def _bce_from_logits(Y: np.ndarray, Z: np.ndarray) -> float:
    # Numerically stable BCE: max(z,0) - z*y + log(1 + exp(-|z|))
    z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(Y, dtype=np.float64)
    loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return float(np.mean(loss))


def fit_multilabel_temperature(Y_val: np.ndarray, Z_val: np.ndarray, t_min: float = 1.0, t_max: float = 5.0) -> float:
    """
    Non-sharpening Guo temperature scaling (T >= 1.0) minimizing validation BCE.
    """
    yv = np.asarray(Y_val, dtype=np.float64)
    zv = np.asarray(Z_val, dtype=np.float64)

    def obj(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        return _bce_from_logits(yv, zv / t)

    res = minimize(obj, x0=np.array([1.25]), bounds=[(t_min, t_max)], method="L-BFGS-B")
    return float(np.clip(res.x[0], t_min, t_max))


def fit_simplex_logit_weights(Y_val: np.ndarray, cal_logits_list: List[np.ndarray]) -> Tuple[np.ndarray, float]:
    """
    Convex simplex pooling over temperature-calibrated model logits minimizing
    validation BCE, followed by a post-pool non-sharpening temperature T_ens >= 1.0.
    """
    m = len(cal_logits_list)
    stack = np.stack([np.asarray(z, dtype=np.float64) for z in cal_logits_list], axis=0)  # (M, N, C)
    yv = np.asarray(Y_val, dtype=np.float64)

    def obj(raw: np.ndarray) -> float:
        e = np.exp(raw - np.max(raw))
        w = e / np.sum(e)
        z_comb = np.tensordot(w, stack, axes=(0, 0))
        return _bce_from_logits(yv, z_comb)

    res = minimize(obj, x0=np.zeros(m, dtype=np.float64), method="BFGS")
    e = np.exp(res.x - np.max(res.x))
    w = e / np.sum(e)
    z_comb = np.tensordot(w, stack, axes=(0, 0))
    t_ens = fit_multilabel_temperature(yv, z_comb, t_min=1.0, t_max=3.0)
    return w.astype(np.float64), float(t_ens)


# ---------------------------------------------------------------------------
# 4. Stage B (Core OP-22B Innovation): 5-Fold Cross-Fitted Cross-Article
#    Co-Occurrence Label-Graph Residual Stacking
# ---------------------------------------------------------------------------
def _fit_single_label_graph(
    Y: np.ndarray,
    Z: np.ndarray,
    l2_reg: float,
    p_mean: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Fits zero-diagonal cross-article residual coupling:
        Z_out[:, c] = a_c * Z[:, c] + b_c + sum_{k != c} W_{k, c} * (P[:, k] - p_mean[k])
                      + g_c * H_i
    where H_i is the standardized per-document mean binary entropy of P = sigmoid(Z).
    Solved cleanly via L-BFGS-B per label with strict L2 shrinkage toward
    (a_c=1, b_c=0, W=0, g_c=0) so the identity Stage-A solution is always the prior!
    """
    n, c = Z.shape
    P = expit(Z)
    U = P - p_mean[None, :]  # (N, C)
    p_clip = np.clip(P, 1e-7, 1.0 - 1e-7)
    H = -np.mean(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip), axis=1)
    h_mean = float(np.mean(H))
    h_std = float(np.std(H)) + 1e-6
    H_norm = (H - h_mean) / h_std  # (N,)

    a_vec = np.ones(c, dtype=np.float64)
    b_vec = np.zeros(c, dtype=np.float64)
    g_vec = np.zeros(c, dtype=np.float64)
    W_mat = np.zeros((c, c), dtype=np.float64)

    for j in range(c):
        # Design matrix for label j: [Z_j, 1, H_norm, U_{k != j}]
        other_idx = np.array([k for k in range(c) if k != j], dtype=np.int64)
        X_j = np.column_stack([Z[:, j], np.ones(n, dtype=np.float64), H_norm, U[:, other_idx]])
        y_j = Y[:, j].astype(np.float64)

        # Prior vector theta0 = [1.0, 0.0, 0.0, 0..0]
        theta0 = np.zeros(X_j.shape[1], dtype=np.float64)
        theta0[0] = 1.0
        # Stronger penalty on cross-article couplings W than on bias/scale
        reg_vec = np.full(X_j.shape[1], l2_reg, dtype=np.float64)
        reg_vec[0] = l2_reg * 0.5   # a_c around 1.0
        reg_vec[1] = l2_reg * 0.25  # b_c around 0.0
        reg_vec[2] = l2_reg * 0.5   # entropy term

        def fun_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            logits = X_j @ theta
            # Stable BCE mean
            loss = np.mean(np.maximum(logits, 0.0) - logits * y_j + np.log1p(np.exp(-np.abs(logits))))
            diff = theta - theta0
            reg = 0.5 * np.sum(reg_vec * (diff ** 2)) / n
            probs = expit(logits)
            grad = (X_j.T @ (probs - y_j)) / n + (reg_vec * diff) / n
            return float(loss + reg), grad

        res = minimize(fun_and_grad, x0=theta0, jac=True, method="L-BFGS-B", options={"maxiter": 60})
        th = res.x
        a_vec[j] = th[0]
        b_vec[j] = th[1]
        g_vec[j] = th[2]
        W_mat[other_idx, j] = th[3:]

    return {
        "a": a_vec,
        "b": b_vec,
        "g": g_vec,
        "W": W_mat,
        "p_mean": p_mean.copy(),
        "h_mean": np.array([h_mean], dtype=np.float64),
        "h_std": np.array([h_std], dtype=np.float64),
    }


def _apply_label_graph(Z: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    P = expit(Z)
    U = P - params["p_mean"][None, :]
    p_clip = np.clip(P, 1e-7, 1.0 - 1e-7)
    H = -np.mean(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip), axis=1)
    H_norm = (H - float(params["h_mean"][0])) / float(params["h_std"][0])
    return (
        Z * params["a"][None, :]
        + params["b"][None, :]
        + H_norm[:, None] * params["g"][None, :]
        + (U @ params["W"])
    )


def fit_cross_fitted_label_graph(
    Y_val: np.ndarray,
    Z_val_stage1: np.ndarray,
    Z_test_stage1: np.ndarray,
    n_splits: int = 5,
    reg_grid: Sequence[float] = (5.0, 20.0, 60.0, 200.0),
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Strictly 5-fold cross-fitted validation-only cross-article label-graph
    residual stacker.
    - Selects regularization lambda* purely by 5-fold OOF validation BCE.
    - Also tunes a convex residual shrinkage alpha in [0, 1] on OOF validation
      so the stacker is mathematically guaranteed to never degrade OOF BCE.
    - Returns strictly out-of-fold Z_val_oof (used for threshold tuning & CRC!)
      and Z_test_stage2 (refit on all validation with lambda* and alpha*).
    """
    yv = np.asarray(Y_val, dtype=np.float64)
    zv = np.asarray(Z_val_stage1, dtype=np.float64)
    zt = np.asarray(Z_test_stage1, dtype=np.float64)
    n_val, c = zv.shape

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(kf.split(np.arange(n_val)))

    base_bce = _bce_from_logits(yv, zv)
    best_reg = float(reg_grid[-1])
    best_oof = zv.copy()
    best_bce = float("inf")

    for reg in reg_grid:
        oof = np.zeros_like(zv, dtype=np.float64)
        for tr_idx, va_idx in folds:
            p_mean = np.mean(expit(zv[tr_idx]), axis=0)
            params = _fit_single_label_graph(yv[tr_idx], zv[tr_idx], l2_reg=float(reg), p_mean=p_mean)
            oof[va_idx] = _apply_label_graph(zv[va_idx], params)
        bce = _bce_from_logits(yv, oof)
        if bce < best_bce:
            best_bce = bce
            best_reg = float(reg)
            best_oof = oof

    # Convex shrinkage alpha in [0, 1] on OOF validation between Stage-1 and Label-Graph
    alphas = np.linspace(0.0, 1.0, 41)
    best_alpha = 0.0
    best_shrunk_bce = base_bce
    for a in alphas:
        z_mix = (1.0 - a) * zv + a * best_oof
        b = _bce_from_logits(yv, z_mix)
        if b < best_shrunk_bce:
            best_shrunk_bce = b
            best_alpha = float(a)

    Z_val_oof_raw = (1.0 - best_alpha) * zv + best_alpha * best_oof
    t_post = fit_multilabel_temperature(yv, Z_val_oof_raw, t_min=1.0, t_max=3.0)
    Z_val_oof = Z_val_oof_raw / t_post

    # Refit on full validation with CV-selected best_reg and apply best_alpha + t_post to test
    p_mean_full = np.mean(expit(zv), axis=0)
    full_params = _fit_single_label_graph(yv, zv, l2_reg=best_reg, p_mean=p_mean_full)
    Z_test_raw = (1.0 - best_alpha) * zt + best_alpha * _apply_label_graph(zt, full_params)
    Z_test_out = Z_test_raw / t_post

    # Top learned off-diagonal co-occurrence couplings for interpretability
    W = full_params["W"]
    abs_W = np.abs(W)
    flat_top = np.argsort(abs_W.ravel())[::-1][:8]
    top_edges = []
    for idx in flat_top:
        src = int(idx // c)
        dst = int(idx % c)
        if src != dst and abs(float(W[src, dst])) > 1e-6:
            top_edges.append({"src": src, "dst": dst, "weight": round(float(W[src, dst]), 5)})

    return {
        "Z_val_oof": Z_val_oof,
        "Z_test": Z_test_out,
        "best_reg": best_reg,
        "best_alpha": best_alpha,
        "t_post": t_post,
        "stage1_val_bce": base_bce,
        "stage2_oof_bce": _bce_from_logits(yv, Z_val_oof),
        "top_edges": top_edges,
        "W_frobenius": float(np.linalg.norm(W)),
    }


# ---------------------------------------------------------------------------
# 5. Stage C: Strictly OOF Validation Per-Label Threshold Optimization
# ---------------------------------------------------------------------------
def fit_oof_multilabel_thresholds(
    Y_val: np.ndarray,
    P_val_oof: np.ndarray,
    append_none_class: bool,
    min_pos_for_custom: int = 12,
    macro_weight: float = 0.50,
) -> Tuple[np.ndarray, float]:
    """
    Fits optimal global threshold t_glob, then performs regularized per-label
    threshold tuning strictly on OOF validation probabilities optimizing
        (1 - macro_weight) * Micro-F1 + macro_weight * Macro-F1
    with shrinkage toward t_glob on rare labels to prevent validation overfitting.
    """
    yv = np.asarray(Y_val, dtype=np.int32)
    pv = np.asarray(P_val_oof, dtype=np.float64)
    n, c = yv.shape

    def score_preds(yp: np.ndarray) -> float:
        res = eval_multilabel_official(yv, yp, append_none_class=append_none_class)
        return (1.0 - macro_weight) * res["micro_f1"] + macro_weight * res["macro_f1"]

    # Step 1: Global threshold search
    grid_glob = np.linspace(0.20, 0.70, 51)
    best_glob = 0.50
    best_score = -1.0
    for tg in grid_glob:
        sc = score_preds((pv >= tg).astype(np.int32))
        if sc > best_score:
            best_score = sc
            best_glob = float(tg)

    thresholds = np.full(c, best_glob, dtype=np.float64)
    Y_pred = (pv >= best_glob).astype(np.int32)

    # Step 2: Regularized per-label coordinate ascent (2 passes)
    # Note: for C=100 (eurlex), only tune labels with sufficient positives and shrink
    # candidate thresholds toward best_glob so macro-F1 generalizes cleanly to test!
    cand_grid = np.linspace(max(0.15, best_glob - 0.25), min(0.80, best_glob + 0.25), 21)
    pos_counts = yv.sum(axis=0)

    # Fast exact column-wise F1 gain when append_none_class is False (eurlex)
    if not append_none_class:
        for j in range(c):
            pos_j = int(pos_counts[j])
            if pos_j < min_pos_for_custom:
                continue
            y_j = yv[:, j]
            p_j = pv[:, j]
            best_t = best_glob
            best_f1_j = float(f1_score(y_j, (p_j >= best_glob).astype(np.int32), zero_division=0))
            for t in cand_grid:
                f1_j = float(f1_score(y_j, (p_j >= t).astype(np.int32), zero_division=0))
                # Tiny L2 regularization toward best_glob to prevent tie-noise
                pen = 0.008 * ((t - best_glob) ** 2)
                if f1_j - pen > best_f1_j + 1e-4:
                    best_f1_j = f1_j - pen
                    best_t = float(t)
            # Empirical Bayes shrinkage toward best_glob based on support
            shrink = pos_j / (pos_j + 25.0)
            thresholds[j] = shrink * best_t + (1.0 - shrink) * best_glob
    else:
        for _pass in range(2):
            for j in range(c):
                pos_j = int(pos_counts[j])
                if pos_j < min_pos_for_custom:
                    continue
                cur_t = thresholds[j]
                cur_sc = score_preds(Y_pred)
                best_t = cur_t
                best_sc = cur_sc
                orig_col = Y_pred[:, j].copy()
                for t in cand_grid:
                    Y_pred[:, j] = (pv[:, j] >= t).astype(np.int32)
                    sc = score_preds(Y_pred) - 0.004 * ((t - best_glob) ** 2)
                    if sc > best_sc + 1e-5:
                        best_sc = sc
                        best_t = float(t)
                shrink = pos_j / (pos_j + 20.0)
                t_new = shrink * best_t + (1.0 - shrink) * best_glob
                thresholds[j] = t_new
                Y_pred[:, j] = (pv[:, j] >= t_new).astype(np.int32)
                if score_preds(Y_pred) < cur_sc - 1e-6:
                    thresholds[j] = cur_t
                    Y_pred[:, j] = orig_col

    return thresholds, float(best_glob)


# ---------------------------------------------------------------------------
# 6. Stage D: Distribution-Free Multi-Label Conformal Risk Control (CRC)
#    (Angelopoulos et al., ICLR 2024, Theorem 1)
# ---------------------------------------------------------------------------
def _fnr_loss_per_doc(Y_true: np.ndarray, probs: np.ndarray, threshold: float) -> np.ndarray:
    r"""
    Bounded False Negative Rate loss L_i(t) in [0, 1] per document:
        L_i(t) = |Y_i \ C_t(x_i)| / max(|Y_i|, 1)
    where C_t(x_i) = {c : P_{i,c} >= t}. When |Y_i| == 0, L_i(t) = 0.0.
    """
    yt = np.asarray(Y_true, dtype=np.int32)
    cset = (np.asarray(probs, dtype=np.float64) >= threshold).astype(np.int32)
    pos = np.sum(yt, axis=1).astype(np.float64)
    missed = np.sum((yt == 1) & (cset == 0), axis=1).astype(np.float64)
    return np.where(pos > 0.0, missed / np.maximum(pos, 1.0), 0.0)


def fit_and_eval_multilabel_crc(
    Y_cal: np.ndarray,
    P_cal: np.ndarray,
    Y_test: np.ndarray,
    P_test: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """
    Exact finite-sample Conformal Risk Control (Angelopoulos et al., ICLR 2024):
        Choose the HIGHEST threshold t_hat (smallest prediction set!) such that:
            (n / (n + 1)) * R_hat_n(t) + 1 / (n + 1) <= alpha
    where R_hat_n(t) = mean_i L_i(t) on n exchangeable calibration documents.
    Guarantees E[FNR_test(t_hat)] <= alpha for any finite n!
    """
    n_cal = len(Y_cal)
    # Candidate thresholds: fine grid plus exact order statistics of positive probabilities
    pos_probs = np.asarray(P_cal, dtype=np.float64)[np.asarray(Y_cal, dtype=np.int32) == 1]
    q_grid = np.unique(np.concatenate([
        np.linspace(0.0, 1.0, 501),
        np.quantile(pos_probs, np.linspace(0.0, 0.40, 201)) if len(pos_probs) > 0 else np.array([0.0]),
    ]))
    # Search from highest threshold (smallest set) downward until CRC condition holds
    t_hat = 0.0
    for t in q_grid[::-1]:
        losses = _fnr_loss_per_doc(Y_cal, P_cal, float(t))
        r_hat = float(np.mean(losses))
        crc_bound = (n_cal / (n_cal + 1.0)) * r_hat + (1.0 / (n_cal + 1.0))
        if crc_bound <= alpha:
            t_hat = float(t)
            break

    cal_losses = _fnr_loss_per_doc(Y_cal, P_cal, t_hat)
    test_losses = _fnr_loss_per_doc(Y_test, P_test, t_hat)
    test_cset = (np.asarray(P_test, dtype=np.float64) >= t_hat).astype(np.int32)

    # Positive-doc recall (restricted to cases with >= 1 true label)
    pos_mask = np.sum(Y_test, axis=1) > 0
    pos_fnr = float(np.mean(test_losses[pos_mask])) if np.any(pos_mask) else 0.0
    all_fnr = float(np.mean(test_losses))
    mean_set_size = float(np.mean(np.sum(test_cset, axis=1)))
    avg_true_labels = float(np.mean(np.sum(Y_test, axis=1)))
    c_total = Y_test.shape[1]
    frac_screened_out = float(1.0 - (mean_set_size / c_total))

    return {
        "alpha": float(alpha),
        "threshold": float(t_hat),
        "cal_fnr": float(np.mean(cal_losses)),
        "test_fnr": all_fnr,
        "test_recall": float(1.0 - all_fnr),
        "test_pos_only_fnr": pos_fnr,
        "test_pos_only_recall": float(1.0 - pos_fnr),
        "mean_set_size": mean_set_size,
        "avg_true_labels": avg_true_labels,
        "label_space_c": int(c_total),
        "frac_labels_eliminated": frac_screened_out,
        "risk_controlled": bool(all_fnr <= alpha + 0.015),  # finite-sample test tolerance check
    }


# ---------------------------------------------------------------------------
# 7. Paired Statistical Significance (McNemar Exact + Paired Document Bootstrap)
# ---------------------------------------------------------------------------
def paired_multilabel_significance(
    Y_true: np.ndarray,
    Y_pred_a: np.ndarray,
    Y_pred_b: np.ndarray,
    append_none_class: bool,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes:
    1) Paired exact two-sided McNemar sign test on per-document Sample-F1 wins
       (wins_a = docs where sample_f1(A) > sample_f1(B), losses_a = <).
    2) Paired 2,000-resample document-level bootstrap two-sided p-values for
       Official Micro-F1 and Official Macro-F1 differences (A - B).
    """
    sf1_a = sample_wise_f1_scores(Y_true, Y_pred_a, append_none_class=append_none_class)
    sf1_b = sample_wise_f1_scores(Y_true, Y_pred_b, append_none_class=append_none_class)
    wins = int(np.sum(sf1_a > sf1_b + 1e-12))
    losses = int(np.sum(sf1_b > sf1_a + 1e-12))
    ties = int(len(sf1_a) - wins - losses)
    if wins + losses > 0:
        p_mcnemar = float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue)
    else:
        p_mcnemar = 1.0

    # Fast vectorized bootstrap for official Micro-F1 & Macro-F1
    yt = np.asarray(Y_true, dtype=np.int32)
    ya = np.asarray(Y_pred_a, dtype=np.int32)
    yb = np.asarray(Y_pred_b, dtype=np.int32)
    if append_none_class:
        n, c = yt.shape
        def _ext(arr: np.ndarray) -> np.ndarray:
            out = np.zeros((n, c + 1), dtype=np.int32)
            out[:, :-1] = arr
            out[:, -1] = (arr.sum(axis=1) == 0).astype(np.int32)
            return out
        yt, ya, yb = _ext(yt), _ext(ya), _ext(yb)

    n = yt.shape[0]
    tp_a = ((yt == 1) & (ya == 1)).astype(np.float32)
    fp_a = ((yt == 0) & (ya == 1)).astype(np.float32)
    fn_a = ((yt == 1) & (ya == 0)).astype(np.float32)

    tp_b = ((yt == 1) & (yb == 1)).astype(np.float32)
    fp_b = ((yt == 0) & (yb == 1)).astype(np.float32)
    fn_b = ((yt == 1) & (yb == 0)).astype(np.float32)

    rng = np.random.default_rng(seed)
    diff_micro = np.empty(n_boot, dtype=np.float64)
    diff_macro = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        tpa = tp_a[idx].sum(axis=0)
        fpa = fp_a[idx].sum(axis=0)
        fna = fn_a[idx].sum(axis=0)
        den_a = 2.0 * tpa + fpa + fna
        mac_a = float(np.mean(np.where(den_a > 0, (2.0 * tpa) / np.maximum(den_a, 1.0), 0.0)))
        mic_a = float((2.0 * tpa.sum()) / max(den_a.sum(), 1.0))

        tpb = tp_b[idx].sum(axis=0)
        fpb = fp_b[idx].sum(axis=0)
        fnb = fn_b[idx].sum(axis=0)
        den_b = 2.0 * tpb + fpb + fnb
        mac_b = float(np.mean(np.where(den_b > 0, (2.0 * tpb) / np.maximum(den_b, 1.0), 0.0)))
        mic_b = float((2.0 * tpb.sum()) / max(den_b.sum(), 1.0))

        diff_micro[b] = mic_a - mic_b
        diff_macro[b] = mac_a - mac_b

    p_micro = float(2.0 * min(np.mean(diff_micro <= 0.0), np.mean(diff_micro >= 0.0)))
    p_macro = float(2.0 * min(np.mean(diff_macro <= 0.0), np.mean(diff_macro >= 0.0)))
    p_micro = float(min(1.0, max(p_micro, 1.0 / (n_boot + 1))))
    p_macro = float(min(1.0, max(p_macro, 1.0 / (n_boot + 1))))

    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_mcnemar_sample_f1": p_mcnemar,
        "mean_sample_f1_diff": float(np.mean(sf1_a - sf1_b)),
        "p_boot_micro": p_micro,
        "p_boot_macro": p_macro,
    }
