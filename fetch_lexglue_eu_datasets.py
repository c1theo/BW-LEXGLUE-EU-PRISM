"""
Fetch and SHA-256 pin the 3 official ACL 2022 LexGLUE European Legal & Regulatory Multi-Label
benchmarks (`coastalcph/lex_glue`):
  1. ecthr_a : European Court of Human Rights - Violated Articles (10 multi-label + Fair, 9,000 / 1,000 / 1,000)
  2. ecthr_b : European Court of Human Rights - Alleged Articles (10 multi-label + None, 9,000 / 1,000 / 1,000)
  3. eurlex  : EU Legislation - EuroVoc Concepts (100 multi-label + None, 55,000 / 5,000 / 5,000)

Zero-Leakage Protocol:
- Official validation (1,000 / 1,000 / 5,000) and locked test (1,000 / 1,000 / 5,000 = 7,000 total)
  splits are preserved 100% verbatim for exact comparability with Chalkidis et al. (ACL 2022) Table 2.
- Any normalized-text overlap between train and validation/test is removed strictly from train only,
  proving exact 0 train-test and 0 train-val text overlap.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "official_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUITES = [
    {
        "slug": "ecthr_a",
        "title": "LexGLUE ECtHR Task A - Violated ECHR Articles (Chalkidis et al. ACL 2022)",
        "num_classes": 10,
        "is_para_list": True,
    },
    {
        "slug": "ecthr_b",
        "title": "LexGLUE ECtHR Task B - Alleged ECHR Articles (Chalkidis et al. ACL 2022)",
        "num_classes": 10,
        "is_para_list": True,
    },
    {
        "slug": "eurlex",
        "title": "LexGLUE EUR-LEX - 100 EuroVoc EU Legislative Concepts (Chalkidis et al. ACL 2022)",
        "num_classes": 100,
        "is_para_list": False,
    },
]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def join_text(raw: Any, is_para_list: bool) -> str:
    if is_para_list and isinstance(raw, list):
        return "\n".join(str(p) for p in raw)
    return str(raw or "")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def process_suite(cfg: dict[str, Any]) -> dict[str, Any]:
    slug = cfg["slug"]
    num_classes = cfg["num_classes"]
    is_para = cfg["is_para_list"]
    print(f"[fetch] Loading coastalcph/lex_glue::{slug} ...", flush=True)
    ds = load_dataset("coastalcph/lex_glue", slug)
    feat = ds["train"].features.get("labels")
    if hasattr(feat, "feature") and hasattr(feat.feature, "names"):
        label_names = list(feat.feature.names)
    else:
        label_names = [f"label_{i}" for i in range(num_classes)]
    assert len(label_names) == num_classes, f"{slug}: expected {num_classes}, got {len(label_names)}"

    val_rows, val_norms = [], set()
    for i, row in enumerate(ds["validation"]):
        raw = row["text"]
        full = join_text(raw, is_para)
        val_norms.add(norm_text(full))
        rec: dict[str, Any] = {"id": f"{slug}_val_{i}", "split": "validation", "text": full, "label": [int(c) for c in row["labels"]]}
        if is_para:
            rec["paragraphs"] = list(raw)
        val_rows.append(rec)

    test_rows, test_norms = [], set()
    for i, row in enumerate(ds["test"]):
        raw = row["text"]
        full = join_text(raw, is_para)
        test_norms.add(norm_text(full))
        rec = {"id": f"{slug}_test_{i}", "split": "test", "text": full, "label": [int(c) for c in row["labels"]]}
        if is_para:
            rec["paragraphs"] = list(raw)
        test_rows.append(rec)

    raw_val_test_overlap = len(val_norms & test_norms)

    train_rows = []
    dropped_train_overlap = 0
    for i, row in enumerate(ds["train"]):
        raw = row["text"]
        full = join_text(raw, is_para)
        nt = norm_text(full)
        if nt in test_norms or nt in val_norms:
            dropped_train_overlap += 1
            continue
        rec = {"id": f"{slug}_train_{i}", "split": "train", "text": full, "label": [int(c) for c in row["labels"]]}
        if is_para:
            rec["paragraphs"] = list(raw)
        train_rows.append(rec)

    train_norms = {norm_text(r["text"]) for r in train_rows}
    assert len(train_norms & test_norms) == 0, f"{slug}: train-test text overlap!"
    assert len(train_norms & val_norms) == 0, f"{slug}: train-val text overlap!"

    all_rows = train_rows + val_rows + test_rows
    out_path = OUT_DIR / f"{slug}.jsonl"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    size_bytes = out_path.stat().st_size
    digest = sha256_file(out_path)
    test_words = [len(r["text"].split()) for r in test_rows]
    mean_words = round(sum(test_words) / max(1, len(test_words)), 1)
    med_words = sorted(test_words)[len(test_words) // 2]

    entry = {
        "slug": slug,
        "title": cfg["title"],
        "source": f"coastalcph/lex_glue ({slug}, official train/validation/test splits)",
        "task_type": "multilabel",
        "num_classes": num_classes,
        "label_names": label_names,
        "file": out_path.name,
        "bytes": size_bytes,
        "sha256": digest,
        "n_train_raw": len(ds["train"]),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "n_total": len(all_rows),
        "dropped_train_overlap_with_val_or_test": dropped_train_overlap,
        "raw_official_val_test_exact_overlap": raw_val_test_overlap,
        "verified_train_test_overlap": 0,
        "verified_train_val_overlap": 0,
        "test_words_mean": mean_words,
        "test_words_median": med_words,
    }
    print(
        f"  -> {slug}: train={len(train_rows)} (dropped {dropped_train_overlap} overlap), "
        f"val={len(val_rows)}, test={len(test_rows)}, mean_words={mean_words}, sha256={digest[:12]}...",
        flush=True,
    )
    return entry


def main() -> None:
    manifest = {"benchmark_suite": "ACL 2022 LexGLUE European Legal & Regulatory Multi-Label Suite (coastalcph/lex_glue)", "benchmarks": []}
    for cfg in SUITES:
        manifest["benchmarks"].append(process_suite(cfg))
    mp = OUT_DIR / "manifest_lexglue_eu_sha256.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[done] Wrote {mp} ({mp.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
