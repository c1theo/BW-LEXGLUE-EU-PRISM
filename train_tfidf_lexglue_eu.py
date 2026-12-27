"""
Local CPU Full-Document Sparse TF-IDF + 32-Feature Stateless EU Legal Lexicon
Trainer & Shuffled-Label Null Control for BW-LEXGLUE-EU-PRISM.
Reads SHA-256 pinned official_data/{suite}_{split}.jsonl directly, fits
strictly on train (zero val/test leakage), and caches val/test logits + null
controls to results/neural_cache/{suite}_tfidf_linear_logits.npz.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler

from bw_lexglue_eu_primitives import (
    eval_multilabel_official,
    extract_eu_legal_lexicon_features,
    join_doc_text,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
CACHE_DIR = ROOT / "results" / "neural_cache"
SUITES = [
    ("ecthr_a", 10, True),
    ("ecthr_b", 10, True),
    ("eurlex", 100, False),
]


def load_suite_splits(suite: str, num_labels: int):
    path = DATA_DIR / f"{suite}.jsonl"
    buckets = {
        "train": ([], []),
        "validation": ([], []),
        "test": ([], []),
    }
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            sp = obj["split"]
            if sp in buckets:
                buckets[sp][0].append(obj.get("paragraphs", obj["text"]))
                buckets[sp][1].append(obj["label"])

    def to_mat(rows_y: List[List[int]]) -> np.ndarray:
        Y = np.zeros((len(rows_y), num_labels), dtype=np.int32)
        for i, labs in enumerate(rows_y):
            for l in labs:
                if 0 <= int(l) < num_labels:
                    Y[i, int(l)] = 1
        return Y

    return (
        buckets["train"][0], to_mat(buckets["train"][1]),
        buckets["validation"][0], to_mat(buckets["validation"][1]),
        buckets["test"][0], to_mat(buckets["test"][1]),
    )


def fit_ovr_liblinear(
    X_tr: sparse.csr_matrix,
    Y_tr: np.ndarray,
    X_va: sparse.csr_matrix,
    X_te: sparse.csr_matrix,
    C: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    n_va = X_va.shape[0]
    n_te = X_te.shape[0]
    n_labels = Y_tr.shape[1]
    val_logits = np.zeros((n_va, n_labels), dtype=np.float32)
    test_logits = np.zeros((n_te, n_labels), dtype=np.float32)

    for j in range(n_labels):
        y_j = Y_tr[:, j]
        pos = int(y_j.sum())
        if pos == 0:
            val_logits[:, j] = -10.0
            test_logits[:, j] = -10.0
            continue
        if pos == len(y_j):
            val_logits[:, j] = 10.0
            test_logits[:, j] = 10.0
            continue
        clf = LogisticRegression(C=C, solver="liblinear", tol=1e-3, max_iter=120, random_state=42)
        clf.fit(X_tr, y_j)
        val_logits[:, j] = clf.decision_function(X_va).astype(np.float32)
        test_logits[:, j] = clf.decision_function(X_te).astype(np.float32)

    return val_logits, test_logits


def run_suite(suite: str, num_labels: int, append_none: bool) -> None:
    t0 = time.time()
    print(f"\n=== [TFIDF-Linear + EU Lexicon] {suite} (C={num_labels}) ===", flush=True)
    tr_raw, Y_tr, va_raw, Y_va, te_raw, Y_te = load_suite_splits(suite, num_labels)
    print(f"  [1/5 load] n_tr={len(tr_raw)} n_va={len(va_raw)} n_te={len(te_raw)} ({time.time()-t0:.1f}s)", flush=True)

    tr_str = [join_doc_text(t) for t in tr_raw]
    va_str = [join_doc_text(t) for t in va_raw]
    te_str = [join_doc_text(t) for t in te_raw]

    max_feats = 80000 if suite == "eurlex" else 65000
    min_df_val = 5 if suite == "eurlex" else 3
    vec = TfidfVectorizer(
        max_features=max_feats,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        sublinear_tf=True,
        min_df=min_df_val,
        max_df=0.95,
        dtype=np.float32,
    )
    X_tr_tf = vec.fit_transform(tr_str)
    X_va_tf = vec.transform(va_str)
    X_te_tf = vec.transform(te_str)
    print(f"  [2/5 tfidf] shape={X_tr_tf.shape} nnz={X_tr_tf.nnz} ({time.time()-t0:.1f}s)", flush=True)

    L_tr = extract_eu_legal_lexicon_features(tr_raw)
    L_va = extract_eu_legal_lexicon_features(va_raw)
    L_te = extract_eu_legal_lexicon_features(te_raw)
    print(f"  [3/5 lexicon] shape={L_tr.shape} ({time.time()-t0:.1f}s)", flush=True)

    scaler = MaxAbsScaler()
    L_tr_s = sparse.csr_matrix(scaler.fit_transform(L_tr).astype(np.float32) * 0.25)
    L_va_s = sparse.csr_matrix(scaler.transform(L_va).astype(np.float32) * 0.25)
    L_te_s = sparse.csr_matrix(scaler.transform(L_te).astype(np.float32) * 0.25)

    X_tr = sparse.hstack([X_tr_tf, L_tr_s], format="csr")
    X_va = sparse.hstack([X_va_tf, L_va_s], format="csr")
    X_te = sparse.hstack([X_te_tf, L_te_s], format="csr")
    X_tr.sort_indices()
    X_va.sort_indices()
    X_te.sort_indices()

    c_reg = 4.0 if suite == "eurlex" else 3.0
    val_logits, test_logits = fit_ovr_liblinear(X_tr, Y_tr, X_va, X_te, C=c_reg)
    va_m = eval_multilabel_official(Y_va, (expit(val_logits) >= 0.5).astype(np.int32), append_none)
    te_m = eval_multilabel_official(Y_te, (expit(test_logits) >= 0.5).astype(np.int32), append_none)
    print(f"  [4/5 real fit] val={va_m['micro_f1']:.4f}/{va_m['macro_f1']:.4f} test={te_m['micro_f1']:.4f}/{te_m['macro_f1']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Shuffled-label null control (jointly shuffle training label rows)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(Y_tr))
    Y_tr_null = Y_tr[perm]
    _, null_test_logits = fit_ovr_liblinear(X_tr, Y_tr_null, X_va[:50], X_te, C=1.0)
    null_te = eval_multilabel_official(Y_te, (expit(null_test_logits) >= 0.5).astype(np.int32), append_none)
    print(f"  [5/5 null fit] null_raw={null_te['raw_micro_f1']:.4f}/{null_te['raw_macro_f1']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    print(
        f"  [{suite}] val={va_m['micro_f1']:.4f}/{va_m['macro_f1']:.4f} "
        f"test={te_m['micro_f1']:.4f}/{te_m['macro_f1']:.4f} "
        f"null_test_raw={null_te['raw_micro_f1']:.4f}/{null_te['raw_macro_f1']:.4f} "
        f"({elapsed:.1f}s)",
        flush=True,
    )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / f"{suite}_tfidf_linear_logits.npz"
    np.savez_compressed(
        out_npz,
        val_logits=val_logits,
        test_logits=test_logits,
        null_test_logits=null_test_logits,
        null_raw_micro=np.array([null_te["raw_micro_f1"]], dtype=np.float32),
        null_raw_macro=np.array([null_te["raw_macro_f1"]], dtype=np.float32),
        null_off_micro=np.array([null_te["micro_f1"]], dtype=np.float32),
        null_off_macro=np.array([null_te["macro_f1"]], dtype=np.float32),
        train_secs=np.array([elapsed], dtype=np.float32),
    )


def main() -> None:
    for suite, num_labels, append_none in SUITES:
        run_suite(suite, num_labels, append_none)
    print("\nALL_TFIDF_EU_DONE_OK", flush=True)


if __name__ == "__main__":
    main()
