# Adaptive & Explainable Phishing Detection (Capstone Project 2)

URL-only phishing detection with traditional ML, evaluated beyond random splits:
domain-disjoint splits, cross-dataset tests, controlled URL mutations, drift analysis,
SHAP + explanation stability, and uncertainty-aware prediction. Deployed with Streamlit.

## 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the data  (put CSVs in `data/`)
| Dataset | Link | Notes |
|---|---|---|
| LegitPhish (primary) | https://data.mendeley.com/datasets/hx4m73v2sf/2 | columns `URL`, `ClassLabel` (1 = legit, 0 = phishing) |
| PhiUSIIL (external) | https://archive.uci.edu/dataset/967/phiusii  (UCI id 967) | columns `URL`, `label` (1 = legit, 0 = phishing) |
| PhishTank (optional, temporal drift) | https://phishtank.org/developer_info.php | needs `url` + `submission_time` |

File names must contain `legitphish` / `phiusiil` (any case), otherwise pass `--primary path` / `--external path`.
**Check the label sanity lines the pipeline prints at step 1** (sample PHISHING vs LEGIT URLs) - if they look swapped, fix `legit_value` in `phishing/data.py`.

## 3. Run the experiments
```bash
python run_pipeline.py --data-dir data                         # real run
python run_pipeline.py --data-dir data --phishtank data/verified_online.csv   # + true temporal drift
```
Faster real run if time is short: `--max-primary 50000 --max-external 40000 --tune-iter 4`.
Everything is written to `artifacts/` (`results_summary.md` = ready-made tables for your report, `figures/`, `tables/`, `results.json`, `model_bundle.joblib`).

## 4. Run the app
```bash
streamlit run app.py
```

## 5. Deploy (free) + custom domain
1. Push to GitHub **including `artifacts/`** (not `data/`). Keep `model_bundle.joblib` < 100 MB (the pipeline warns; use `--deploy-model LightGBM` if needed).
2. share.streamlit.io -> New app -> pick repo, main file `app.py`.
3. App settings -> custom domain `project.bennysmechanic.online`, then add the `CNAME` record for `project` at your DNS provider.

## Design decisions worth writing in your report
- **Features** are URL-string only, with scheme and `www.` stripped (public datasets often have legit = https, phishing = http; the model should not learn that).
- **Domain-disjoint split** by registered domain (`tldextract`). A class with < 20 domains (LegitPhish's legit class: Wikipedia + Stack Overflow) is split at row level and this is reported. PhiUSIIL has many legit domains, so a fully domain-disjoint test is also run there (`domain_disjoint_PhiUSIIL`), plus cross-dataset A->B and B->A.
- **Final model** is trained on LegitPhish + PhiUSIIL pooled (otherwise it would call most non-Wikipedia sites phishing); evaluated on held-out *domains*.
- **Model selection** = 0.4 domain-disjoint macro-F1 + 0.4 cross-dataset macro-F1 + 0.2 mean macro-F1 under URL mutations; deployable = tree models (needed for SHAP).
- **SVM** = linear SVM with sigmoid calibration (RBF-SVC is too slow on 100k rows).
- **Drift**: the `distribution_shift_stream` result is *distribution shift* (LegitPhish -> PhiUSIIL), not temporal drift. True temporal drift is only computed with a timestamped PhishTank file, and there the legit URLs are not time-ordered (stated limitation).
- **Mutations** keep the dataset label by assumption (offline strings, never visited).
