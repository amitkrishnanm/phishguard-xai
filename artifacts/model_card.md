# Model Card: Adaptive & Explainable Phishing URL Detector

## 1. Model Details
- **Selected architecture:** `LightGBM` (selected via `0.4 * domain-disjoint F1 + 0.4 * cross-dataset F1 + 0.2 * adversarial mutation F1` across tree models)
- **Hyperparameters:** `{'reg_lambda': 0, 'num_leaves': 31, 'n_estimators': 200, 'min_child_samples': 20, 'learning_rate': 0.05, 'colsample_bytree': 0.9}`
- **Calibration:** Isotonic Regression fitted on a held-out domain-disjoint validation split
- **Feature set:** 42 offline URL lexical, brand-spoofing, and static Tranco reputation features (scheme and `www.` stripped)
- **Training pool:** LegitPhish + PhiUSIIL + benign_paths (pooled, de-duplicated)

## 2. Intended Use & Decision Policy
- **Primary use:** Decision-support triage for suspicious URLs via calibrated probability, SHAP local explanations, and structural red flags.
- **3-way uncertainty rule:**
  - `p <= 0.08` -> **Legitimate**
  - `p >= 0.75` -> **Phishing**
  - `0.08 < p < 0.75` -> **Uncertain - Requires Further Review**
- **Out-of-scope:** Autonomous blocking without human review, post-compromise payload inspection, or guaranteeing a URL's safety.

## 3. Held-Out Domain-Disjoint Performance (Pooled Test Set)
- **Calibrated Macro-F1:** `0.9294` | **ROC-AUC:** `0.9719` | **PR-AUC:** `0.9717` | **FPR:** `0.0108`
- **Calibration:** Brier `0.0526 -> 0.0571` | ECE `0.0100 -> 0.0228`
- **Abstention summary:** Coverage `64.6%`, Decided Accuracy `0.9899`, High-Confidence Errors (`>= 0.90`): `210 -> 210`
- Benign-paths FPR **before** pooling (`LightGBM` trained on LegitPhish only): `0.6551`

### Per-Source Held-Out Breakdown
| Source | Test Rows | Accuracy | FPR | Macro-F1 |
|---|---:|---:|---:|---:|
| `benign_paths` | 7,073 | 0.9779 | 0.0221 | 0.49442458899213726 |
| `legitphish` | 15,644 | 0.9865 | 0.0041 | 0.9856822229164339 |
| `phiusiil` | 10,061 | 0.8127 | 0.0031 | 0.8029299685052652 |

## 4. Known Limitations & Risks
- **URL-string boundary:** Predictions use offline URL syntax and a static Tranco Top-1M snapshot (multi-tenant cloud/free hosts excluded from Tranco trust). Sophisticated phishing on clean-looking compromised domains may evade URL-only features.
- **Adversarial mutations:** Offline URL mutations assume label preservation and degrade performance on obfuscated paths/character substitutions.
- **Temporal drift:** PhishTank temporal evaluation orders phishing URLs chronologically against non-time-ordered legitimate samples; production deployments should monitor rolling accuracy with ADWIN/Page-Hinkley and retrain only after validation.
