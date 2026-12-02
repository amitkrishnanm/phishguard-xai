# Results summary (auto-generated)

## Data cleaning

|                           | LegitPhish            | PhiUSIIL              | benign_paths   |
|:--------------------------|:----------------------|:----------------------|:---------------|
| name                      | LegitPhish            | PhiUSIIL              | benign_paths   |
| rows_raw                  | 101219                | 235795                | 344821         |
| dropped_missing           | 1                     | 0                     | 0              |
| dropped_invalid           | 0                     | 8                     | 1              |
| dropped_label_conflicts   | 0                     | 0                     | 0              |
| dropped_exact_duplicates  | 346                   | 437                   | 21             |
| rows_clean                | 100872                | 80000                 | 50000          |
| phishing                  | 63492                 | 33981                 | 0              |
| legitimate                | 37380                 | 46019                 | 50000          |
| unique_domains            | 62797                 | 61743                 | 19016          |
| unique_domains_phishing   | 26248                 | 16459                 | 0              |
| unique_domains_legitimate | 36556                 | 45302                 | 19016          |
| top_legit_domain_share    | 0.0027287319422150884 | 0.0009126665073121972 | 0.03644        |
| subsampled_to             | nan                   | 80000                 | 50000          |


## Domain-disjoint split (LegitPhish)

`{'n_train': 68592, 'n_val': 12105, 'n_test': 20175, 'test_phishing_share': 0.6294423791821562, 'domains_per_class': {0: 36556, 1: 26248}, 'row_level_classes': [], 'train_test_domain_overlap_domain_split_classes': 0, 'notes': []}`


## Feature selection (LightGBM, domain-disjoint test)

| subset                 |   n_features |   fit_s |   pred_ms_per_1k |   dd_macro_f1 |   cross_macro_f1 |
|:-----------------------|-------------:|--------:|-----------------:|--------------:|-----------------:|
| all_features           |           42 |  0.4113 |           1.3824 |        0.9969 |           0.8154 |
| mutual_information     |           15 |  0.4196 |           1.4063 |        0.9932 |           0.8139 |
| rfe                    |           15 |  0.3487 |           1.1078 |        0.9972 |           0.7998 |
| permutation_importance |           15 |  0.4381 |           1.3729 |        0.9964 |           0.8079 |
| consensus              |           15 |  0.4271 |           1.2344 |        0.9979 |           0.8098 |


## Model comparison (macro-F1 / ROC-AUC / FPR)

| model              | setting   | strategy                 |   macro_f1 |     f1 |   roc_auc |   pr_auc |    fpr |   fit_s |   pred_ms_per_1k |
|:-------------------|:----------|:-------------------------|-----------:|-------:|----------:|---------:|-------:|--------:|-----------------:|
| LogisticRegression | default   | random_split             |     0.9977 | 0.9983 |    1      |   1      | 0.0019 |  0.1223 |           0.2099 |
| LogisticRegression | default   | domain_disjoint          |     0.9948 | 0.9962 |    0.9989 |   0.9988 | 0.0096 |  0.1234 |           0.1644 |
| LogisticRegression | default   | cross_dataset_A_to_B     |     0.8148 | 0.7561 |    0.9138 |   0.9236 | 0.0004 |  0.1234 |           0.1644 |
| LogisticRegression | tuned     | domain_disjoint          |     0.9948 | 0.9962 |    0.9989 |   0.9988 | 0.0096 |  0.1159 |           0.167  |
| LogisticRegression | tuned     | cross_dataset_A_to_B     |     0.8148 | 0.7561 |    0.9138 |   0.9236 | 0.0004 |  0.1159 |           0.167  |
| LogisticRegression | default   | cross_dataset_B_to_A     |     0.9869 | 0.9905 |    0.9981 |   0.997  | 0.0326 |  0.1689 |           0.1865 |
| LogisticRegression | default   | domain_disjoint_PhiUSIIL |     0.9167 | 0.8996 |    0.9503 |   0.9548 | 0.0204 |  0.149  |           0.1867 |
| DecisionTree       | default   | random_split             |     0.999  | 0.9993 |    0.9995 |   0.9995 | 0.0011 |  0.1719 |           0.1318 |
| DecisionTree       | default   | domain_disjoint          |     0.9866 | 0.9901 |    0.9945 |   0.9939 | 0.0122 |  0.1562 |           0.1221 |
| DecisionTree       | default   | cross_dataset_A_to_B     |     0.7996 | 0.7336 |    0.8149 |   0.7874 | 0.0002 |  0.1562 |           0.1221 |
| DecisionTree       | tuned     | domain_disjoint          |     0.991  | 0.9933 |    0.9857 |   0.9882 | 0.0131 |  0.1382 |           0.1164 |
| DecisionTree       | tuned     | cross_dataset_A_to_B     |     0.8116 | 0.7514 |    0.8126 |   0.8091 | 0.0001 |  0.1382 |           0.1164 |
| DecisionTree       | default   | cross_dataset_B_to_A     |     0.9855 | 0.9895 |    0.9934 |   0.9923 | 0.0361 |  0.1605 |           0.1053 |
| DecisionTree       | default   | domain_disjoint_PhiUSIIL |     0.9169 | 0.9001 |    0.9471 |   0.9374 | 0.0229 |  0.1258 |           0.1556 |
| RandomForest       | default   | random_split             |     0.9995 | 0.9996 |    1      |   1      | 0.0013 |  0.5837 |           1.8909 |
| RandomForest       | default   | domain_disjoint          |     0.9938 | 0.9955 |    0.9999 |   1      | 0.0154 |  0.503  |           1.2915 |
| RandomForest       | default   | cross_dataset_A_to_B     |     0.8097 | 0.7487 |    0.8953 |   0.9094 | 0      |  0.503  |           1.2915 |
| RandomForest       | tuned     | domain_disjoint          |     0.9915 | 0.9937 |    0.9999 |   1      | 0.015  |  0.9985 |           1.2992 |
| RandomForest       | tuned     | cross_dataset_A_to_B     |     0.8029 | 0.7385 |    0.8851 |   0.8763 | 0      |  0.9985 |           1.2992 |
| RandomForest       | default   | cross_dataset_B_to_A     |     0.9878 | 0.9911 |    0.9958 |   0.9951 | 0.0304 |  0.7312 |           0.7617 |
| RandomForest       | default   | domain_disjoint_PhiUSIIL |     0.9163 | 0.8998 |    0.9498 |   0.9548 | 0.0269 |  0.6068 |           2.3761 |
| SVM                | default   | random_split             |     0.9986 | 0.9989 |    1      |   1      | 0.0015 |  0.7507 |           0.3213 |
| SVM                | default   | domain_disjoint          |     0.9964 | 0.9973 |    0.999  |   0.999  | 0.0071 |  0.472  |           0.2823 |
| SVM                | default   | cross_dataset_A_to_B     |     0.8244 | 0.7702 |    0.9027 |   0.9145 | 0.0005 |  0.472  |           0.2823 |
| SVM                | tuned     | domain_disjoint          |     0.9964 | 0.9973 |    0.999  |   0.999  | 0.0071 |  0.474  |           0.2691 |
| SVM                | tuned     | cross_dataset_A_to_B     |     0.8244 | 0.7702 |    0.9027 |   0.9145 | 0.0005 |  0.474  |           0.2691 |
| SVM                | default   | cross_dataset_B_to_A     |     0.9877 | 0.991  |    0.9926 |   0.9901 | 0.0307 |  3.0982 |           0.3067 |
| SVM                | default   | domain_disjoint_PhiUSIIL |     0.9162 | 0.8989 |    0.9491 |   0.9539 | 0.019  |  2.6672 |           0.3217 |
| XGBoost            | default   | random_split             |     0.9996 | 0.9997 |    1      |   1      | 0.0008 |  0.5495 |           0.6757 |
| XGBoost            | default   | domain_disjoint          |     0.993  | 0.9949 |    0.9999 |   1      | 0.0144 |  0.6661 |           0.6104 |
| XGBoost            | default   | cross_dataset_A_to_B     |     0.8145 | 0.7556 |    0.8936 |   0.9067 | 0      |  0.6661 |           0.6104 |
| XGBoost            | tuned     | domain_disjoint          |     0.9942 | 0.9957 |    0.9999 |   1      | 0.013  |  0.3941 |           0.37   |
| XGBoost            | tuned     | cross_dataset_A_to_B     |     0.8145 | 0.7557 |    0.89   |   0.9102 | 0      |  0.3941 |           0.37   |
| XGBoost            | default   | cross_dataset_B_to_A     |     0.9902 | 0.9928 |    0.9929 |   0.9894 | 0.0245 |  0.582  |           0.5074 |
| XGBoost            | default   | domain_disjoint_PhiUSIIL |     0.9191 | 0.9024 |    0.9514 |   0.9559 | 0.0168 |  0.4875 |           0.639  |
| LightGBM           | default   | random_split             |     0.9997 | 0.9998 |    1      |   1      | 0.0005 |  0.4301 |           1.3126 |
| LightGBM           | default   | domain_disjoint          |     0.9969 | 0.9977 |    1      |   1      | 0.0039 |  0.4519 |           1.4018 |
| LightGBM           | default   | cross_dataset_A_to_B     |     0.8154 | 0.7569 |    0.9009 |   0.9149 | 0      |  0.4519 |           1.4018 |
| LightGBM           | tuned     | domain_disjoint          |     0.9965 | 0.9974 |    1      |   1      | 0.0052 |  0.2571 |           0.7692 |
| LightGBM           | tuned     | cross_dataset_A_to_B     |     0.8162 | 0.7581 |    0.8849 |   0.9044 | 0      |  0.2571 |           0.7692 |
| LightGBM           | default   | cross_dataset_B_to_A     |     0.9867 | 0.9903 |    0.9963 |   0.9958 | 0.0332 |  0.6571 |           1.8256 |
| LightGBM           | default   | domain_disjoint_PhiUSIIL |     0.9137 | 0.8967 |    0.9483 |   0.9535 | 0.0306 |  0.491  |           1.6582 |


## Robustness to URL mutations (change in macro-F1)

| model              |   char_substitution |   irrelevant_components |   path_modification |   query_param_modification |   subdomain_insertion |   url_encoding |
|:-------------------|--------------------:|------------------------:|--------------------:|---------------------------:|----------------------:|---------------:|
| DecisionTree       |             -0.5906 |                 -0.5884 |             -0.5077 |                    -0.5991 |               -0.0029 |        -0.5947 |
| LightGBM           |             -0.5274 |                 -0.4828 |             -0.4844 |                    -0.0079 |               -0.009  |        -0.5645 |
| LogisticRegression |             -0.3343 |                 -0.6056 |             -0.261  |                    -0.6084 |               -0.2693 |        -0.44   |
| RandomForest       |             -0.5931 |                 -0.4984 |             -0.5247 |                     0.0025 |               -0      |        -0.5635 |
| SVM                |             -0.3773 |                 -0.6096 |             -0.3324 |                    -0.6095 |               -0.0108 |        -0.4798 |
| XGBoost            |             -0.5463 |                 -0.5048 |             -0.4988 |                    -0      |               -0.0025 |        -0.5865 |


Mean change per mutation (worst first): `{'irrelevant_components': -0.5483, 'url_encoding': -0.5382, 'char_substitution': -0.4949, 'path_modification': -0.4348, 'query_param_modification': -0.3037, 'subdomain_insertion': -0.0491}`


## Model selection

`{'score_formula': '0.4*domain-disjoint macro-F1 + 0.4*cross-dataset macro-F1 + 0.2*mean mutated macro-F1 (renormalised if no external data); deployable = tree models (SHAP)', 'scores': {'DecisionTree': 0.8228419229932111, 'RandomForest': 0.8432261689865821, 'XGBoost': 0.8507506002783792, 'LightGBM': 0.8551610114317307}, 'selected': 'LightGBM', 'selected_params': {'reg_lambda': 0, 'num_leaves': 31, 'n_estimators': 200, 'min_child_samples': 20, 'learning_rate': 0.05, 'colsample_bytree': 0.9}}`


## Final model (LightGBM, trained on LegitPhish + PhiUSIIL + benign_paths (pooled, de-duplicated))

- Calibrated test macro-F1: 0.9294, ROC-AUC 0.9719, FPR 0.0108

- Brier raw -> calibrated: 0.0526 -> 0.0571; ECE 0.0100 -> 0.0228

- Uncertainty thresholds: {'legit_below': 0.08, 'phishing_above': 0.75, 'targets_met': True}; test: {'coverage': 0.6455854536579413, 'uncertain_rate': 0.3544145463420587, 'accuracy_decided': 0.9899343131231984, 'fpr_decided': 0.0028370284753598822, 'fnr_decided': 0.01597389213328753}

- High-confidence errors (confidence>=0.9): 210 -> 210 after abstention


## Explanation stability (SHAP top-K Jaccard under mutation)

| mutation                 |   jaccard_top3 |   jaccard_top5 |   prediction_flip_rate |   mean_abs_prob_change |
|:-------------------------|---------------:|---------------:|-----------------------:|-----------------------:|
| subdomain_insertion      |         0.6497 |         0.7673 |                 0.37   |                 0.29   |
| path_modification        |         0.657  |         0.6767 |                 0.2133 |                 0.1402 |
| query_param_modification |         0.7303 |         0.6921 |                 0.0433 |                 0.0542 |
| url_encoding             |         0.6923 |         0.6963 |                 0.08   |                 0.0687 |
| char_substitution        |         0.67   |         0.6833 |                 0.2333 |                 0.173  |
| irrelevant_components    |         0.6    |         0.5814 |                 0.0533 |                 0.0666 |


## Drift

```
{
 "distribution_shift_stream": {
  "note": "Primary-test followed by external dataset. This is DISTRIBUTION SHIFT, not true temporal drift.",
  "boundary_index": 20175,
  "window": 2504,
  "detectors": {
   "available": true,
   "ADWIN": [
    20255
   ],
   "ADWIN_n_detections": 1,
   "PageHinkley": [
    20266,
    21472,
    21931,
    22655,
    24952,
    26196,
    28952,
    30795,
    33245,
    33695,
    36650,
    39281,
    39941,
    40383,
    41685,
    43024,
    44128,
    45481,
    46988,
    47525
   ],
   "PageHinkley_n_detections": 66
  },
  "accuracy_before": 0.996728624535316,
  "accuracy_after": 0.83455
 },
 "temporal": {
  "note": "Phishing = PhishTank in time order; legitimate URLs are sampled from the pool and are NOT time-ordered.",
  "train_chunks": [
   0,
   1
  ],
  "per_chunk": [
   {
    "chunk": 2,
    "start": "2024-08-09",
    "end": "2024-11-19",
    "macro_f1": 0.985999873998866,
    "recall_phishing": 0.989,
    "fpr": 0.017
   },
   {
    "chunk": 3,
    "start": "2024-11-19",
    "end": "2025-11-03",
    "macro_f1": 0.9558685391228553,
    "recall_phishing": 0.9292,
    "fpr": 0.0174
   },
   {
    "chunk": 4,
    "start": "2025-11-03",
    "end": "2026-04-02",
    "macro_f1": 0.9610872517945604,
    "recall_phishing": 0.943,
    "fpr": 0.0208
   },
   {
    "chunk": 5,
    "start": "2026-04-02",
    "end": "2026-12-02",
    "macro_f1": 0.8608292023342554,
    "recall_phishing": 0.7438,
    "fpr": 0.0182
   }
  ],
  "detectors": {
   "available": true,
   "ADWIN": [
    10847,
    30303
   ],
   "ADWIN_n_detections": 2,
   "PageHinkley": [
    10604,
    18217,
    28613,
    30232,
    30759,
    33416,
    34237,
    35838,
    36101,
    38002,
    38777,
    39927
   ],
   "PageHinkley_n_detections": 12
  }
 }
}
```
