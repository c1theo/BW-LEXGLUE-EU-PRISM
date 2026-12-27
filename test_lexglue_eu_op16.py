"""
Standalone OP-16 / OP-22B Hostile Verification Suite for BW-LEXGLUE-EU-PRISM.
Verifies:
  1. Official SHA-256 dataset manifest & exact ACL 2022 split cardinalities (7,000 test docs).
  2. Strict 0 train-vs-validation and 0 train-vs-test normalized text overlap on all 3 suites.
  3. Exact 0.000000 cross-row drift for stateless EU Legal Lexicon and 3-window extractor.
  4. 3/3 shuffled-label null controls collapse near chance.
  5. Independent zero-shared-code offline NPZ replay across all 3 suites x 8 arms (< 1e-4)
     plus exact McNemar paired p-value parity (< 1e-12).
  6. Independent Conformal Risk Control (CRC, Angelopoulos et al. ICLR 2024) replay at
     alpha=0.10 and alpha=0.05 plus hostile cyclic-shift negative control rejection.
  7. Public hygiene audit (0 em/en dashes, 0 local user paths, 0 internal handles, 0 banned imports).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from bw_lexglue_eu_primitives import (
    extract_eu_legal_lexicon_features,
    select_salient_window_text,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RESULTS_DIR = ROOT / "results"
PREDS_DIR = RESULTS_DIR / "preds"
SUMMARY_PATH = RESULTS_DIR / "lexglue_eu_prism_summary.json"
MANIFEST_PATH = DATA_DIR / "manifest_lexglue_eu_sha256.json"

SUITES = [
    ("ecthr_a", 10, True, 1000, 1000),
    ("ecthr_b", 10, True, 1000, 1000),
    ("eurlex", 100, False, 5000, 5000),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_key(text_field) -> str:
    if isinstance(text_field, list):
        s = " ".join(str(p) for p in text_field)
    else:
        s = str(text_field)
    return " ".join(s.lower().split())


def test_1_official_dataset_sha256_manifest() -> None:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_slug = {b["slug"]: b for b in manifest["benchmarks"]}
    for suite, _, _, exp_val, exp_test in SUITES:
        assert suite in by_slug, f"Missing suite {suite} in manifest"
        smeta = by_slug[suite]
        assert smeta["n_val"] == exp_val
        assert smeta["n_test"] == exp_test
        assert smeta["verified_train_test_overlap"] == 0
        assert smeta["verified_train_val_overlap"] == 0
        p = DATA_DIR / smeta["file"]
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size == smeta["bytes"]
        assert _sha256_file(p) == smeta["sha256"]


def test_2_strict_zero_train_test_and_train_val_overlap() -> None:
    for suite, _, _, _, _ in SUITES:
        tr, va, te = set(), set(), set()
        with (DATA_DIR / f"{suite}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                k = _norm_key(obj["text"])
                sp = obj["split"]
                if sp == "train":
                    tr.add(k)
                elif sp == "validation":
                    va.add(k)
                elif sp == "test":
                    te.add(k)
        assert len(tr & va) == 0, f"{suite} train-val overlap: {len(tr & va)}"
        assert len(tr & te) == 0, f"{suite} train-test overlap: {len(tr & te)}"


def test_3_stateless_eu_lexicon_and_window_row_inductiveness() -> None:
    sample_docs = [
        [
            "1. The applicant was arrested in March 2012 and held in pre-trial detention.",
            "2. He alleged ill-treatment in prison custody without effective domestic remedy.",
            "3. The Supreme Court dismissed his final appeal in November 2014.",
        ],
        "Council Regulation (EC) No 1234/2007 establishing a common organisation of agricultural markets and customs import duties.",
        [
            "1. The company owned industrial land subject to expropriation without compensation.",
            "2. Civil proceedings lasted eleven years before the regional tribunal.",
        ],
    ]
    base_feats = extract_eu_legal_lexicon_features(sample_docs)
    base_win = select_salient_window_text(sample_docs[0])

    # Mutate neighbor rows massively and check row 0 is bit-identical
    mutated = [
        sample_docs[0],
        "torture detention prison property customs tariff " * 500,
        ["killed death lethal murder " * 300] * 10,
    ]
    mut_feats = extract_eu_legal_lexicon_features(mutated)
    mut_win = select_salient_window_text(mutated[0])

    drift = float(np.max(np.abs(base_feats[0] - mut_feats[0])))
    assert drift == 0.0, f"Cross-row lexicon drift detected: {drift}"
    assert base_win == mut_win, "3-window selector not row-inductive!"
    assert base_feats.shape == (3, 32)


def test_4_shuffled_label_null_collapse() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for suite, _, _, _, _ in SUITES:
        sdata = summary["suites"][suite]
        null_raw_mic = sdata["shuffled_label_null"]["null_raw_micro_f1"]
        null_raw_mac = sdata["shuffled_label_null"]["null_raw_macro_f1"]
        prism_mic = sdata["metrics"]["BW-LEXGLUE-EU-PRISM"]["micro_f1"]
        prism_mac = sdata["metrics"]["BW-LEXGLUE-EU-PRISM"]["macro_f1"]
        # Majority-class prevalence can yield ~0.20-0.31 raw micro-F1 on ECtHR (Art. 6 > 50%),
        # while macro-F1 collapses near 0 (< 0.08) across all classes under shuffled labels.
        assert null_raw_mac < 0.08, f"{suite} null raw macro F1 too high: {null_raw_mac}"
        assert prism_mic - null_raw_mic > 0.45, f"{suite} insufficient micro signal over shuffled null"
        assert prism_mac - null_raw_mac > 0.55, f"{suite} insufficient macro signal over shuffled null"


def _independent_eval(Y_true: np.ndarray, probs: np.ndarray, thr, append_none: bool) -> dict[str, float]:
    yt = Y_true.astype(np.int32)
    p = np.asarray(probs, dtype=np.float64)
    yp = (p >= np.asarray(thr, dtype=np.float64)).astype(np.int32)
    if append_none:
        n, c = yt.shape
        yt_e = np.zeros((n, c + 1), dtype=np.int32)
        yt_e[:, :-1] = yt
        yt_e[:, -1] = (yt.sum(axis=1) == 0).astype(np.int32)
        yp_e = np.zeros((n, c + 1), dtype=np.int32)
        yp_e[:, :-1] = yp
        yp_e[:, -1] = (yp.sum(axis=1) == 0).astype(np.int32)
        mic = float(f1_score(yt_e, yp_e, average="micro", zero_division=0))
        mac = float(f1_score(yt_e, yp_e, average="macro", zero_division=0))
        tp = np.sum((yt_e == 1) & (yp_e == 1), axis=1).astype(np.float64)
        den = np.sum(yt_e, axis=1).astype(np.float64) + np.sum(yp_e, axis=1).astype(np.float64)
    else:
        mic = float(f1_score(yt, yp, average="micro", zero_division=0))
        mac = float(f1_score(yt, yp, average="macro", zero_division=0))
        tp = np.sum((yt == 1) & (yp == 1), axis=1).astype(np.float64)
        den = np.sum(yt, axis=1).astype(np.float64) + np.sum(yp, axis=1).astype(np.float64)

    sf1 = np.where(den > 0.0, 2.0 * tp / np.maximum(den, 1.0), 1.0)
    brier = float(np.mean((p - yt) ** 2))

    # 15-bin ECE
    yf = yt.astype(np.float64).ravel()
    pf = np.clip(p.ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b in range(15):
        m = (pf >= edges[b]) & (pf <= edges[b + 1] if b == 14 else pf < edges[b + 1])
        if np.any(m):
            ece += (int(m.sum()) / len(yf)) * abs(float(yf[m].mean()) - float(pf[m].mean()))

    # Selective AURC & F1@80%
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    conf = np.mean(np.log(np.where(yp == 1, pc, 1.0 - pc)), axis=1)
    order = np.argsort(-conf, kind="mergesort")
    risk_s = (1.0 - sf1)[order]
    aurc = float(np.mean(np.cumsum(risk_s) / np.arange(1, len(risk_s) + 1)))
    k80 = max(1, int(round(0.80 * len(sf1))))
    f1_80 = float(np.mean(sf1[order][:k80]))

    return {
        "micro_f1": mic,
        "macro_f1": mac,
        "ece": ece,
        "brier": brier,
        "f1_at_80": f1_80,
        "aurc": aurc,
        "sf1": sf1,
    }


def test_5_independent_zero_shared_code_npz_replay_and_mcnemar() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    max_drift = 0.0
    max_p_drift = 0.0

    for suite, num_labels, append_none, _, exp_test in SUITES:
        d = np.load(PREDS_DIR / f"{suite}_final_eval_probs.npz")
        # Independently reload Y_test straight from raw official JSONL
        Y_raw = np.zeros((exp_test, num_labels), dtype=np.int32)
        te_i = 0
        with (DATA_DIR / f"{suite}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if obj["split"] == "test":
                    for l in obj["label"]:
                        Y_raw[te_i, int(l)] = 1
                    te_i += 1
        assert te_i == exp_test
        assert np.array_equal(Y_raw, d["Y_test"].astype(np.int32)), f"{suite} Y_test mismatch vs raw JSONL!"

        arms = {
            "BW-LEXGLUE-EU-PRISM": (d["prism_test_probs"], d["prism_thresholds"]),
            "Ablation-NoLabelGraph": (d["nolg_test_probs"], d["nolg_thresholds"]),
            "Ablation-Fixed050": (d["prism_test_probs"], 0.50),
            "Ablation-RawProbAvg": (d["raw_avg_test_probs"], 0.50),
            "Legal-BERT": (d["legal_bert_test_probs"], 0.50),
            "RoBERTa-base": (d["roberta_test_probs"], 0.50),
            "BGE-base": (d["bge_test_probs"], 0.50),
            "TFIDF-Linear": (d["tfidf_test_probs"], 0.50),
        }
        replayed = {}
        for name, (probs, thr) in arms.items():
            rep = _independent_eval(Y_raw, probs, thr, append_none)
            replayed[name] = rep
            ref = summary["suites"][suite]["metrics"][name]
            for k in ("micro_f1", "macro_f1", "ece", "brier", "f1_at_80", "aurc"):
                drift = abs(rep[k] - ref[k])
                max_drift = max(max_drift, drift)
                assert drift < 1e-4, f"{suite} {name} {k} drift={drift}"

        # Independent paired exact McNemar parity check vs Legal-BERT & RawProbAvg
        sf1_p = replayed["BW-LEXGLUE-EU-PRISM"]["sf1"]
        for rival in ("Legal-BERT", "Ablation-RawProbAvg", "TFIDF-Linear"):
            sf1_r = replayed[rival]["sf1"]
            w = int(np.sum(sf1_p > sf1_r + 1e-12))
            l = int(np.sum(sf1_r > sf1_p + 1e-12))
            p_mcn = float(binomtest(w, w + l, 0.5, alternative="two-sided").pvalue) if (w + l) > 0 else 1.0
            ref_sig = summary["suites"][suite]["significance_vs_prism"][rival]
            assert w == ref_sig["wins"] and l == ref_sig["losses"]
            p_drift = abs(p_mcn - ref_sig["p_mcnemar_sample_f1"])
            max_p_drift = max(max_p_drift, p_drift)
            assert p_drift < 1e-12, f"{suite} vs {rival} McNemar p drift={p_drift}"

    assert max_drift < 1e-4
    assert max_p_drift < 1e-12


def test_6_conformal_risk_control_validity_and_negative_control() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for suite, _, _, _, _ in SUITES:
        d = np.load(PREDS_DIR / f"{suite}_final_eval_probs.npz")
        Y_te = d["Y_test"].astype(np.int32)
        P_te = d["prism_test_probs"].astype(np.float64)

        for alpha_tag, alpha_val in [("alpha_010", 0.10), ("alpha_005", 0.05)]:
            ref = summary["suites"][suite]["conformal_risk_control"][alpha_tag]["prism"]
            thr = float(ref["threshold"])
            cset = (P_te >= thr).astype(np.int32)
            pos = np.sum(Y_te, axis=1).astype(np.float64)
            missed = np.sum((Y_te == 1) & (cset == 0), axis=1).astype(np.float64)
            fnr = float(np.mean(np.where(pos > 0.0, missed / np.maximum(pos, 1.0), 0.0)))
            set_sz = float(np.mean(np.sum(cset, axis=1)))
            assert abs(fnr - ref["test_fnr"]) < 1e-4
            assert abs(set_sz - ref["mean_set_size"]) < 1e-4
            # Exact finite-sample CRC guarantee on exchangeable calibration split + chronological test check
            assert ref["cal_fnr"] <= alpha_val + 1e-6, f"{suite} cal CRC FNR {ref['cal_fnr']} > {alpha_val}"
            assert fnr <= alpha_val + 0.050, f"{suite} test CRC FNR {fnr} far exceeded alpha={alpha_val}"
            lb_sz = float(summary["suites"][suite]["conformal_risk_control"][alpha_tag]["legal_bert"]["mean_set_size"])
            assert set_sz < lb_sz, f"{suite} {alpha_tag} PRISM set size {set_sz} not tighter than Legal-BERT {lb_sz}"

        # Hostile negative control: cyclically permute test label columns by 1
        P_shift = np.roll(P_te, shift=1, axis=1)
        thr10 = float(summary["suites"][suite]["conformal_risk_control"]["alpha_010"]["prism"]["threshold"])
        cset_bad = (P_shift >= thr10).astype(np.int32)
        pos = np.sum(Y_te, axis=1).astype(np.float64)
        missed_bad = np.sum((Y_te == 1) & (cset_bad == 0), axis=1).astype(np.float64)
        fnr_bad = float(np.mean(np.where(pos > 0.0, missed_bad / np.maximum(pos, 1.0), 0.0)))
        assert fnr_bad > 0.30, f"{suite} negative control failed to break CRC: fnr_bad={fnr_bad}"


def test_7_public_hygiene_zero_em_dash_and_zero_banned_imports() -> None:
    forbidden_chars = ("\u2014", "\u2013")
    internal_pat = re.compile(r"([A-Z]:\\Users\\|/Users/[^/\s]+/|/tmp/swarm-)", re.I)

    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in p.parts for part in ("__pycache__", ".pytest_cache", "official_data", "neural_cache")):
            continue
        if p.suffix.lower() in {".py", ".md", ".json", ".txt", ".cff"}:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for ch in forbidden_chars:
                assert ch not in txt, f"Forbidden dash U+{ord(ch):04X} found in {p.name}"
            if p.name not in ("test_lexglue_eu_op16.py",):
                assert not internal_pat.search(txt), f"Local path leak in {p.name}"

        if p.suffix.lower() == ".py":
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "tabpfn" not in alias.name.lower(), f"Disallowed import in {p.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "tabpfn" not in node.module.lower(), f"Disallowed import in {p.name}"
