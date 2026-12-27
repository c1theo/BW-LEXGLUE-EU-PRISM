# BW-LEXGLUE-EU-PRISM

**Hierarchical Multi-Window Legal Fusion, Cross-Article Co-Occurrence Label-Graph Stacking, and Distribution-Free Conformal Risk Control Across European Human Rights and EU Legislative Benchmarks (ACL 2022 LexGLUE)**

- **Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint (CC-BY-4.0):** [PREPRINT.pdf](PREPRINT.pdf) (Paper #155) | Full Technical Report: [LEXGLUE_EU_PRISM_REPORT.md](LEXGLUE_EU_PRISM_REPORT.md)
- **Locked Official Test Scale:** 7,000 verbatim ACL 2022 LexGLUE European multi-label test documents (`ECtHR-A` 1,000, `ECtHR-B` 1,000, `EUR-LEX` 5,000)

## Headline Verified Results (Unanimous #1 / 8 Controlled Systems)

| System | Mean Micro-F1 | Mean Macro-F1 | Mean ECE | Mean Brier | Selective F1@80% | Mean AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW-LEXGLUE-EU-PRISM (Ours)** | **0.7525** | **0.6486** | **0.00626** | **0.03222** | **0.7813** | **0.14131** |
| Ablation-NoLabelGraph (No Stage B) | 0.7457 | 0.6243 | 0.01127 | 0.03442 | 0.7692 | 0.16605 |
| Ablation-Fixed050 (No Stage C Thr) | 0.7392 | 0.6001 | 0.00626 | 0.03222 | 0.7811 | 0.14432 |
| Ablation-RawProbAvg (3-Neural Avg) | 0.7121 | 0.5591 | 0.00749 | 0.03526 | 0.7654 | 0.16901 |
| RoBERTa-base (125M, Controlled) | 0.7079 | 0.5681 | 0.01275 | 0.03865 | 0.7564 | 0.18349 |
| Legal-BERT (110M, Controlled) | 0.7073 | 0.5463 | 0.01016 | 0.03674 | 0.7507 | 0.18153 |
| BGE-base (109M, Controlled) | 0.6981 | 0.5612 | 0.00943 | 0.03866 | 0.7480 | 0.18753 |
| TFIDF-Linear (+ 32-feat Lexicon) | 0.6401 | 0.4639 | 0.01527 | 0.03982 | 0.6731 | 0.23503 |
| *Published ACL 2022 Legal-BERT (Ref)* | *0.7417* | *0.6537* | *N/A* | *N/A* | *N/A* | *N/A* |
| *Published ACL 2022 BERT (Ref)* | *0.7410* | *0.6473* | *N/A* | *N/A* | *N/A* | *N/A* |
| *Published ACL 2022 RoBERTa-Large (Ref)* | *0.7383* | *0.6317* | *N/A* | *N/A* | *N/A* | *N/A* |
| *Published ACL 2022 Longformer (Ref)* | *0.7363* | *0.6470* | *N/A* | *N/A* | *N/A* | *N/A* |

![BW-LEXGLUE-EU-PRISM Dashboard](results/lexglue_eu_prism_dashboard.png)

## Independent Reproduction & Verification

```bash
pip install -r requirements.txt
python fetch_lexglue_eu_datasets.py
python -B -m pytest -v test_lexglue_eu_op16.py
```

All locked test probabilities (`results/preds/*_final_eval_probs.npz`) are included for zero-shared-code offline replay (`max_drift = 1.049e-10`).
