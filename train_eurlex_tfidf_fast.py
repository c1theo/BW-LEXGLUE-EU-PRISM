"""
Fast parallel-CPU trainer for EUR-LEX TFIDF-Linear + 32-feat EU Legal Lexicon
+ Shuffled-Label Null Control. Calls the exact same stateless
extract_eu_legal_lexicon_features across 8 worker processes and fits 100 binary
liblinear classifiers across 8 threads (liblinear releases the GIL).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler

from bw_lexglue_eu_primitives import (
    eval_multilabel_official,
    extract_eu_legal_lexicon_features,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
CACHE_DIR = ROOT / "results" / "neural_cache"


def _lex_chunk(chunk: List[str]) -> np.ndarray:
    return extract_eu_legal_lexicon_features(chunk)


def parallel_lexicon(texts: List[str], n_workers: int = 8) -> np.ndarray:
    n = len(texts)
    step = max(1, (n + n_workers - 1) // n_workers)
    chunks = [texts[i:i + step] for i in range(0, n, step)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_lex_chunk, chunks))
    return np.vstack(parts)


def fit_ovr_parallel(
    X_tr: sparse.csr_matrix,
    Y_tr: np.ndarray,
    X_va: sparse.csr_matrix,
    X_te: sparse.csr_matrix,
    C: float = 4.0,
    n_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    n_labels = Y_tr.shape[1]
    val_logits = np.zeros((X_va.shape[0], n_labels), dtype=np.float32)
    test_logits = np.zeros((X_te.shape[0], n_labels), dtype=np.float32)

    def fit_one(j: int) -> Tuple[int, np.ndarray, np.ndarray]:
        y_j = Y_tr[:, j]
        pos = int(y_j.sum())
        if pos == 0:
            return j, np.full(X_va.shape[0], -10.0, np.float32), np.full(X_te.shape[0], -10.0, np.float32)
        if pos == len(y_j):
            return j, np.full(X_va.shape[0], 10.0, np.float32), np.full(X_te.shape[0], 10.0, np.float32)
        clf = LogisticRegression(C=C, solver="liblinear", tol=1e-3, max_iter=80, random_state=42)
        clf.fit(X_tr, y_j)
        return (
            j,
            clf.decision_function(X_va).astype(np.float32),
            clf.decision_function(X_te).astype(np.float32),
        )

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for j, vl, tl in ex.map(fit_one, range(n_labels)):
            val_logits[:, j] = vl
            test_logits[:, j] = tl
    return val_logits, test_logits


def main() -> None:
    t0 = time.time()
    print("=== [Fast Parallel TFIDF-Linear + EU Lexicon] eurlex (C=100) ===", flush=True)
    path = DATA_DIR / "eurlex.jsonl"
    tr_s, va_s, te_s = [], [], []
    tr_y, va_y, te_y = [], [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            sp = o["split"]
            if sp == "train":
                tr_s.append(o["text"]); tr_y.append(o["label"])
            elif sp == "validation":
                va_s.append(o["text"]); va_y.append(o["label"])
            elif sp == "test":
                te_s.append(o["text"]); te_y.append(o["label"])

    def to_mat(rows: List[List[int]]) -> np.ndarray:
        Y = np.zeros((len(rows), 100), dtype=np.int32)
        for i, labs in enumerate(rows):
            for l in labs:
                if 0 <= int(l) < 100:
                    Y[i, int(l)] = 1
        return Y

    Y_tr, Y_va, Y_te = to_mat(tr_y), to_mat(va_y), to_mat(te_y)
    print(f"  [1/5 load] n_tr={len(tr_s)} n_va={len(va_s)} n_te={len(te_s)} ({time.time()-t0:.1f}s)", flush=True)

    vec = TfidfVectorizer(
        max_features=75000,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        sublinear_tf=True,
        min_df=5,
        max_df=0.95,
        dtype=np.float32,
    )
    X_tr_tf = vec.fit_transform(tr_s)
    X_va_tf = vec.transform(va_s)
    X_te_tf = vec.transform(te_s)
    print(f"  [2/5 tfidf] shape={X_tr_tf.shape} nnz={X_tr_tf.nnz} ({time.time()-t0:.1f}s)", flush=True)

    L_tr = parallel_lexicon(tr_s, n_workers=8)
    L_va = parallel_lexicon(va_s, n_workers=8)
    L_te = parallel_lexicon(te_s, n_workers=8)
    print(f"  [3/5 lexicon] shape={L_tr.shape} ({time.time()-t0:.1f}s)", flush=True)

    scaler = MaxAbsScaler()
    L_tr_s = sparse.csr_matrix(scaler.fit_transform(L_tr).astype(np.float32) * 0.25)
    L_va_s = sparse.csr_matrix(scaler.transform(L_va).astype(np.float32) * 0.25)
    L_te_s = sparse.csr_matrix(scaler.transform(L_te).astype(np.float32) * 0.25)

    X_tr = sparse.hstack([X_tr_tf, L_tr_s], format="csr")
    X_va = sparse.hstack([X_va_tf, L_va_s], format="csr")
    X_te = sparse.hstack([X_te_tf, L_te_s], format="csr")
    X_tr.sort_indices(); X_va.sort_indices(); X_te.sort_indices()

    val_logits, test_logits = fit_ovr_parallel(X_tr, Y_tr, X_va, X_te, C=4.0, n_threads=8)
    va_m = eval_multilabel_official(Y_va, (expit(val_logits) >= 0.5).astype(np.int32), False)
    te_m = eval_multilabel_official(Y_te, (expit(test_logits) >= 0.5).astype(np.int32), False)
    print(f"  [4/5 real fit] val={va_m['micro_f1']:.4f}/{va_m['macro_f1']:.4f} test={te_m['micro_f1']:.4f}/{te_m['macro_f1']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    rng = np.random.default_rng(2026)
    Y_tr_null = Y_tr[rng.permutation(len(Y_tr))]
    _, null_test_logits = fit_ovr_parallel(X_tr, Y_tr_null, X_va[:50], X_te, C=1.0, n_threads=8)
    null_te = eval_multilabel_official(Y_te, (expit(null_test_logits) >= 0.5).astype(np.int32), False)
    print(f"  [5/5 null fit] null_raw={null_te['raw_micro_f1']:.4f}/{null_te['raw_macro_f1']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / "eurlex_tfidf_linear_logits.npz"
    np.savez_compressed(
        out_npz,
        val_logits=val_logits,
        test_logits=test_logits,
        null_test_logits=null_test_logits,
        null_raw_micro=np.array([null_te["raw_micro_f1"]], dtype=np.float32),
        null_raw_macro=np.array([null_te["raw_macro_f1"]], dtype=np.float32),
        null_off_micro=np.array([null_te["micro_f1"]], dtype=np.float32),
        null_off_macro=np.array([null_te["macro_f1"]], dtype=np.float32),
        train_secs=np.array([time.time() - t0], dtype=np.float32),
    )
    print(f"[SAVED] {out_npz} ({out_npz.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    main()
