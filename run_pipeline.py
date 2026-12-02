#!/usr/bin/env python
"""Adaptive & Explainable Phishing Detection -- full experiment pipeline.

    python run_pipeline.py --data-dir data                 # real run
    python run_pipeline.py --data-dir data --quick         # fast run on subsampled data

Outputs (in --out, default ./artifacts): model_bundle.joblib, results.json, results_summary.md,
tables/*.csv and figures/*.png. Internal label convention: 1 = phishing, 0 = legitimate.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from phishing.data import (clean, domain_disjoint_split, find_file, group_ids, load_raw, metrics_from_proba)
from phishing.features import (FEATURE_NAMES, MUTATIONS, export_tranco_gz, featurize, mutate_url,
                               normalize_url, registered_domain)
from phishing.models import (MODEL_NAMES, TREE_MODELS, IsotonicCalibrated, choose_thresholds, decide,
                             expected_calibration_error, fit_predict, make_model, shap_matrix, topk_jaccard,
                             tune, uncertainty_summary)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


# ================================================================== splitting helpers
def three_way(df, te_frac, va_frac, seed):
    """Train/val/test split that is domain-disjoint for every class with enough domains (see
    data.domain_disjoint_split); classes with too few domains are split at row level."""
    y = df.label.values
    trv, te, info = domain_disjoint_split(df, te_frac, seed, return_info=True)
    sub = df.iloc[trv].reset_index(drop=True)
    tr_rel, va_rel, info2 = domain_disjoint_split(sub, va_frac, seed + 1, return_info=True)
    tr, va = trv[tr_rel], trv[va_rel]
    notes = []
    if info["row_level_classes"]:
        names = {0: "legitimate", 1: "phishing"}
        notes.append("class(es) %s have < 20 registered domains -> split at ROW level for that class "
                     "(domain-disjoint only for the other class)" % [names[c] for c in info["row_level_classes"]])
    for nm_, idx in (("train", tr), ("val", va), ("test", te)):
        yy = y[idx]
        if (yy == 1).sum() < 30 or (yy == 0).sum() < 30:
            notes.append(f"WARNING: {nm_} split has very few samples of one class")
    rep = dict(n_train=len(tr), n_val=len(va), n_test=len(te),
               test_phishing_share=float(y[te].mean()),
               domains_per_class=info["domains_per_class"],
               row_level_classes=info["row_level_classes"],
               train_test_domain_overlap_domain_split_classes=info["domain_overlap_dd_classes"], notes=notes)
    return tr, va, te, rep


# ================================================================== EDA
def eda(df, X, name, figdir):
    d = X.copy()
    d["class"] = df.label.map({0: "legitimate", 1: "phishing"}).values
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    sns.countplot(data=d, x="class", ax=ax[0, 0], hue="class", legend=False)
    ax[0, 0].set_title("Class distribution")
    sns.histplot(data=d, x=np.log10(d.url_length + 1), hue="class", bins=40, ax=ax[0, 1], element="step")
    ax[0, 1].set_title("URL length (log10)")
    sns.countplot(data=d.assign(sub=d.num_subdomains.clip(upper=5)), x="sub", hue="class", ax=ax[0, 2])
    ax[0, 2].set_title("Number of subdomains (5 = 5+)")
    sns.boxplot(data=d, x="class", y=d.num_special_chars.clip(upper=d.num_special_chars.quantile(.99)),
                ax=ax[1, 0], hue="class", legend=False)
    ax[1, 0].set_title("Special characters")
    sns.barplot(data=d, x="class", y="susp_keyword_count", ax=ax[1, 1], hue="class", legend=False)
    ax[1, 1].set_title("Mean suspicious keywords")
    sns.histplot(data=d, x="digit_ratio", hue="class", bins=40, ax=ax[1, 2], element="step")
    ax[1, 2].set_title("Digit ratio")
    fig.suptitle(f"EDA - {name}")
    fig.tight_layout()
    fig.savefig(figdir / f"eda_{name}_overview.png", dpi=110)
    plt.close(fig)

    plt.figure(figsize=(11, 9))
    sns.heatmap(X.corr(), cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .6})
    plt.title(f"Feature correlation - {name}")
    plt.tight_layout()
    plt.savefig(figdir / f"eda_{name}_correlation.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for a, lab, t in ((ax[0], 0, "legitimate"), (ax[1], 1, "phishing")):
        df[df.label == lab].domain.value_counts().head(12).iloc[::-1].plot.barh(ax=a)
        a.set_title(f"Top domains - {t}")
    fig.tight_layout()
    fig.savefig(figdir / f"eda_{name}_top_domains.png", dpi=110)
    plt.close(fig)
    return {"feature_means_by_class": d.groupby("class")[["url_length", "num_subdomains", "num_special_chars",
                                                           "susp_keyword_count", "digit_ratio", "url_entropy"]].mean().round(3).to_dict()}


def dataset_shift(Xa, Xb, figdir, n=5000, seed=0):
    rows = []
    for c in Xa.columns:
        a = Xa[c].sample(min(n, len(Xa)), random_state=seed)
        b = Xb[c].sample(min(n, len(Xb)), random_state=seed)
        rows.append((c, float(ks_2samp(a, b).statistic)))
    t = pd.DataFrame(rows, columns=["feature", "ks_statistic"]).sort_values("ks_statistic", ascending=False)
    plt.figure(figsize=(8, 7))
    sns.barplot(data=t.head(20), y="feature", x="ks_statistic", color="#4C72B0")
    plt.title("Feature distribution shift between datasets (KS statistic)")
    plt.tight_layout()
    plt.savefig(figdir / "eda_dataset_shift.png", dpi=110)
    plt.close()
    return t


# ================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--primary", default=None, help="path to LegitPhish CSV")
    ap.add_argument("--external", default=None, help="path to PhiUSIIL CSV")
    ap.add_argument("--benign-paths", default=None, help="optional path to real-world benign URLs with paths CSV")
    ap.add_argument("--phishtank", default=None, help="optional PhishTank CSV (needs url + submission_time)")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-primary", type=int, default=150000)
    ap.add_argument("--max-external", type=int, default=80000)
    ap.add_argument("--max-benign-paths", type=int, default=50000)
    ap.add_argument("--tune-iter", type=int, default=8)
    ap.add_argument("--topk-features", type=int, default=15)
    ap.add_argument("--deploy-model", default=None, choices=TREE_MODELS,
                    help="force the model that is deployed in the app (default: best composite score)")
    ap.add_argument("--quick", action="store_true", help="tiny/fast run for smoke tests")
    args = ap.parse_args()
    seed = args.seed
    if args.quick:
        args.max_primary, args.max_external, args.max_benign_paths, args.tune_iter = 6000, 6000, 3000, 2

    out = Path(args.out)
    figdir, tabdir = out / "figures", out / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)
    if export_tranco_gz(out / "tranco_top1m.txt.gz"):
        log("Exported compact offline Tranco snapshot to artifacts/tranco_top1m.txt.gz")
    R = {"args": vars(args)}
    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- 1. load + clean
    log("1/10 Loading and cleaning datasets")
    p_path = args.primary or find_file(args.data_dir, "legitphish")
    if not p_path:
        raise SystemExit(f"LegitPhish CSV not found in {args.data_dir}/ (expected a file with 'legitphish' in its name)")
    e_path = args.external or find_file(args.data_dir, "phiusiil")
    b_path = args.benign_paths or find_file(args.data_dir, "benign_paths")
    P, rep_p = clean(load_raw(p_path, "legitphish"), "LegitPhish", args.max_primary, seed)
    R["cleaning"] = {"LegitPhish": rep_p}
    E = None
    if e_path:
        E, rep_e = clean(load_raw(e_path, "phiusiil"), "PhiUSIIL", args.max_external, seed)
        R["cleaning"]["PhiUSIIL"] = rep_e
    else:
        log("   !! PhiUSIIL not found - cross-dataset evaluation and pooled training will be skipped")
    B_df = None
    if b_path:
        B_df, rep_b = clean(load_raw(b_path, "benign_paths"), "benign_paths", args.max_benign_paths, seed)
        R["cleaning"]["benign_paths"] = rep_b
    for k, v in R["cleaning"].items():
        df_ref = P if k == "LegitPhish" else (E if k == "PhiUSIIL" else B_df)
        log(f"   {k}: {v['rows_clean']:,} rows | phishing {v['phishing']:,} | legit {v['legitimate']:,} | "
            f"legit domains {v['unique_domains_legitimate']:,} | top legit domain share {v['top_legit_domain_share'] or 0:.2f}")
        log(f"   {k} sample label check -> PHISHING: {list(load_sample(df_ref, 1))} | "
            f"LEGIT: {list(load_sample(df_ref, 0))}")

    # ---------------------------------------------------------------- 2. features + EDA
    log("2/10 Feature extraction + EDA")
    t = time.time()
    XP = featurize(P.url, verbose=True)
    R["feature_extraction_ms_per_url"] = (time.time() - t) / len(P) * 1000
    XE = featurize(E.url, verbose=True) if E is not None else None
    XB = featurize(B_df.url, verbose=True) if B_df is not None else None
    R["eda"] = {"LegitPhish": eda(P, XP, "LegitPhish", figdir)}
    if E is not None:
        R["eda"]["PhiUSIIL"] = eda(E, XE, "PhiUSIIL", figdir)
        ks = dataset_shift(XP, XE, figdir)
        ks.to_csv(tabdir / "dataset_shift_ks.csv", index=False)
        R["dataset_shift_top5"] = ks.head(5).to_dict("records")
    yP = P.label.values
    yE = E.label.values if E is not None else None

    # ---------------------------------------------------------------- 3. splits
    log("3/10 Domain-disjoint split (LegitPhish)")
    tr, va, te, split_rep = three_way(P, 0.2, 0.15, seed)
    tv = np.concatenate([tr, va])
    R["split_primary"] = split_rep
    log(f"   {split_rep}")

    # ---------------------------------------------------------------- 4. feature selection
    log("4/10 Feature selection (MI, RFE, permutation importance)")
    K = min(args.topk_features, len(FEATURE_NAMES))
    sub = rng.choice(tr, min(20000, len(tr)), replace=False)
    mi = mutual_info_classif(XP.iloc[sub], yP[sub], random_state=seed)
    mi_rank = pd.Series(mi, index=FEATURE_NAMES).rank(ascending=False)
    sc = StandardScaler().fit(XP.iloc[sub])
    rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=K, step=2).fit(sc.transform(XP.iloc[sub]), yP[sub])
    rfe_rank = pd.Series(rfe.ranking_, index=FEATURE_NAMES).astype(float)
    lg = make_model("LightGBM", seed).fit(XP.iloc[tr], yP[tr])
    vs = rng.choice(va, min(6000, len(va)), replace=False)
    pi = permutation_importance(lg, XP.iloc[vs], yP[vs], n_repeats=5, scoring="f1_macro", random_state=seed, n_jobs=1)
    perm_rank = pd.Series(pi.importances_mean, index=FEATURE_NAMES).rank(ascending=False)
    consensus = ((mi_rank + rfe_rank.rank() + perm_rank) / 3).sort_values()
    subsets = {"all_features": list(FEATURE_NAMES),
               "mutual_information": list(mi_rank.sort_values().index[:K]),
               "rfe": list(rfe_rank.sort_values().index[:K]),
               "permutation_importance": list(perm_rank.sort_values().index[:K]),
               "consensus": list(consensus.index[:K])}
    fs_rows = []
    for nm, cols in subsets.items():
        m, (pd_, pc_), fs, ms = fit_predict("LightGBM", XP.iloc[tv][cols], yP[tv],
                                            [XP.iloc[te][cols], XE[cols] if E is not None else XP.iloc[te][cols]], seed)
        row = dict(subset=nm, n_features=len(cols), fit_s=fs, pred_ms_per_1k=ms,
                   dd_macro_f1=metrics_from_proba(yP[te], pd_)["macro_f1"],
                   cross_macro_f1=metrics_from_proba(yE, pc_)["macro_f1"] if E is not None else np.nan)
        fs_rows.append(row)
        log(f"   {nm:24s} n={len(cols):2d} DD-F1={row['dd_macro_f1']:.4f} cross-F1={row['cross_macro_f1']:.4f}")
    FS = pd.DataFrame(fs_rows)
    FS.to_csv(tabdir / "feature_selection.csv", index=False)
    pd.DataFrame({"mutual_info": mi, "mi_rank": mi_rank.values, "rfe_rank": rfe_rank.values,
                  "perm_importance": pi.importances_mean, "perm_rank": perm_rank.values,
                  "consensus_rank": consensus.reindex(FEATURE_NAMES).values}, index=FEATURE_NAMES
                 ).sort_values("consensus_rank").to_csv(tabdir / "feature_rankings.csv")
    base_row = FS[FS.subset == "all_features"].iloc[0]
    cons_row = FS[FS.subset == "consensus"].iloc[0]
    # Keep all 42 features unless consensus meaningfully beats all_features on BOTH domain-disjoint and cross-dataset
    # (prevents dropping rare, high-precision cybersecurity indicators like brand_mismatch, typosquat_hit, has_punycode, is_cloud_or_free_host)
    keep_reduced = (
        cons_row.dd_macro_f1 > base_row.dd_macro_f1 + 0.002
        and (np.isnan(cons_row.cross_macro_f1) or cons_row.cross_macro_f1 > base_row.cross_macro_f1 + 0.002)
    )
    feat_cols = subsets["consensus"] if keep_reduced else list(FEATURE_NAMES)
    R["feature_selection"] = {
        "table": FS.to_dict("records"),
        "subsets": subsets,
        "chosen": "consensus" if keep_reduced else "all_features",
        "chosen_features": feat_cols,
        "reason": "Consensus top-K outperformed all_features on both protocols"
        if keep_reduced else "Retained all 42 features to preserve rare cybersecurity indicators (brand spoofing, punycode, cloud hosting) at negligible inference cost",
    }
    log(f"   -> using {'consensus top-%d' % K if keep_reduced else f'all {len(feat_cols)}'} features")

    # ---------------------------------------------------------------- 5. tuning
    log("5/10 Hyper-parameter tuning (GroupKFold on training domains only)")
    best_params, tune_scores = {}, {}
    for nm in MODEL_NAMES:
        t = time.time()
        bp, bs = tune(nm, XP.iloc[tv][feat_cols], yP[tv], group_ids(P)[tv], n_iter=args.tune_iter, seed=seed)
        best_params[nm], tune_scores[nm] = bp, bs
        log(f"   {nm:19s} cv macro-F1={bs if bs is None else round(bs, 4)} params={bp} ({time.time() - t:.0f}s)")
    R["tuning"] = {"best_params": best_params, "cv_macro_f1": tune_scores}

    # ---------------------------------------------------------------- 6. model comparison + generalisation + robustness
    log("6/10 Model comparison: random split vs domain-disjoint vs cross-dataset")
    rows = []

    def add(model, setting, strategy, m, fit_s, ms):
        rows.append(dict(model=model, setting=setting, strategy=strategy, **m, fit_s=fit_s, pred_ms_per_1k=ms))

    rtr, rte = train_test_split(np.arange(len(P)), test_size=0.2, stratify=yP, random_state=seed)
    mut_sample = rng.choice(te, min(3000, len(te)), replace=False)
    mut_urls = {k: [mutate_url(u, k, np.random.default_rng(seed + i)) for i, u in enumerate(P.url.values[mut_sample])]
                for k in MUTATIONS}
    mut_X = {k: featurize(v)[feat_cols] for k, v in mut_urls.items()}
    XPf = XP[feat_cols]
    XEf = XE[feat_cols] if E is not None else None
    fitted, rob_rows = {}, []
    for nm in MODEL_NAMES:
        # a) random split (default params) - the 'optimistic' protocol
        _, (p,), fs, ms = fit_predict(nm, XPf.iloc[rtr], yP[rtr], [XPf.iloc[rte]], seed)
        add(nm, "default", "random_split", metrics_from_proba(yP[rte], p), fs, ms)
        # b) domain-disjoint split: default and tuned
        for setting, prm in (("default", {}), ("tuned", best_params[nm])):
            lists = [XPf.iloc[te]] + ([XEf] if E is not None else [])
            m, probs, fs, ms = fit_predict(nm, XPf.iloc[tv], yP[tv], lists, seed, prm)
            add(nm, setting, "domain_disjoint", metrics_from_proba(yP[te], probs[0]), fs, ms)
            if E is not None:
                add(nm, setting, "cross_dataset_A_to_B", metrics_from_proba(yE, probs[1]), fs, ms)
            if setting == "tuned":
                fitted[nm] = m
                base_p = metrics_from_proba(yP[mut_sample], m.predict_proba(XPf.iloc[mut_sample])[:, 1])
                for k in MUTATIONS:
                    mm = metrics_from_proba(yP[mut_sample], m.predict_proba(mut_X[k])[:, 1])
                    rob_rows.append(dict(model=nm, mutation=k, macro_f1=mm["macro_f1"], recall=mm["recall"], fpr=mm["fpr"],
                                         clean_macro_f1=base_p["macro_f1"], delta_macro_f1=mm["macro_f1"] - base_p["macro_f1"],
                                         delta_recall=mm["recall"] - base_p["recall"], delta_fpr=mm["fpr"] - base_p["fpr"]))
        if E is not None:
            # c) reverse direction (train on PhiUSIIL, test on LegitPhish) and domain-disjoint inside PhiUSIIL
            _, (p,), fs, ms = fit_predict(nm, XEf, yE, [XPf], seed)
            add(nm, "default", "cross_dataset_B_to_A", metrics_from_proba(yP, p), fs, ms)
            etr, eva, ete, _ = three_way(E, 0.2, 0.1, seed)
            _, (p,), fs, ms = fit_predict(nm, XEf.iloc[np.concatenate([etr, eva])], yE[np.concatenate([etr, eva])], [XEf.iloc[ete]], seed)
            add(nm, "default", "domain_disjoint_PhiUSIIL", metrics_from_proba(yE[ete], p), fs, ms)
        log(f"   {nm:19s} done")
    CMP = pd.DataFrame(rows)
    ROB = pd.DataFrame(rob_rows)
    CMP.to_csv(tabdir / "model_comparison.csv", index=False)
    ROB.to_csv(tabdir / "robustness_by_mutation.csv", index=False)
    R["model_comparison"] = CMP.to_dict("records")
    R["robustness"] = ROB.to_dict("records")

    # figures: strategies + robustness heatmap
    d = CMP[(CMP.setting.isin(["default", "tuned"]))].copy()
    d["strategy_setting"] = d.strategy + np.where(d.setting == "tuned", " (tuned)", "")
    plt.figure(figsize=(13, 6))
    sns.barplot(data=d, x="model", y="macro_f1", hue="strategy_setting")
    plt.ylim(max(0, d.macro_f1.min() - .05), 1.0)
    plt.title("Macro-F1 by evaluation strategy")
    plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(figdir / "model_comparison_strategies.png", dpi=110)
    plt.close()
    hm = ROB.pivot(index="model", columns="mutation", values="delta_macro_f1")
    plt.figure(figsize=(11, 5))
    sns.heatmap(hm, annot=True, fmt=".3f", cmap="RdYlGn", center=0)
    plt.title("Change in macro-F1 after URL mutation (tuned models, domain-disjoint test sample)")
    plt.tight_layout()
    plt.savefig(figdir / "robustness_heatmap.png", dpi=110)
    plt.close()
    R["worst_mutations_by_mean_delta"] = ROB.groupby("mutation").delta_macro_f1.mean().sort_values().round(4).to_dict()

    # ---------------------------------------------------------------- model selection
    tuned_dd = CMP[(CMP.setting == "tuned") & (CMP.strategy == "domain_disjoint")].set_index("model")
    tuned_cross = CMP[(CMP.setting == "tuned") & (CMP.strategy == "cross_dataset_A_to_B")].set_index("model")
    robust = ROB.groupby("model").macro_f1.mean()
    score = {}
    for nm in TREE_MODELS:  # SHAP TreeExplainer needs a tree model for deployment
        parts, w = [tuned_dd.loc[nm, "macro_f1"] * .4], .4
        if E is not None:
            parts.append(tuned_cross.loc[nm, "macro_f1"] * .4)
            w += .4
        parts.append(robust[nm] * .2)
        w += .2
        score[nm] = float(sum(parts) / w)
    best = args.deploy_model or max(score, key=score.get)
    R["model_selection"] = {"score_formula": "0.4*domain-disjoint macro-F1 + 0.4*cross-dataset macro-F1 + 0.2*mean mutated macro-F1 "
                                             "(renormalised if no external data); deployable = tree models (SHAP)",
                            "scores": score, "selected": best, "selected_params": best_params[best]}
    log(f"7/10 Selected model: {best} (score {score[best]:.4f})")

    # ---------------------------------------------------------------- 7. final pooled model + calibration + uncertainty
    log("8/10 Final model on pooled data, calibration + uncertainty thresholds")
    if B_df is not None:
        # Measure real-world benign-path false-positive rate before pooling path-rich benign URLs
        p_pre = fitted[best].predict_proba(XB[feat_cols])[:, 1]
        R["benign_paths_fpr_before_pooling"] = float((p_pre >= 0.5).mean())
    frames = [P] + ([E] if E is not None else []) + ([B_df] if B_df is not None else [])
    x_frames = [XP] + ([XE] if E is not None else []) + ([XB] if B_df is not None else [])
    if len(frames) > 1:
        pool = pd.concat(frames, ignore_index=True)
        pool_X = pd.concat(x_frames, ignore_index=True)
        dup = pool.url.duplicated(keep="first")
        pool, pool_X = pool[~dup].reset_index(drop=True), pool_X[~dup.values].reset_index(drop=True)
        names_used = ["LegitPhish"] + (["PhiUSIIL"] if E is not None else []) + (["benign_paths"] if B_df is not None else [])
        trained_on = " + ".join(names_used) + " (pooled, de-duplicated)"
    else:
        pool, pool_X, trained_on = P.copy(), XP.copy(), "LegitPhish only (NOTE: narrow benign coverage)"
    pf = pool_X[feat_cols]
    yB = pool.label.values
    btr, bva, bte, brep = three_way(pool, 0.15, 0.15, seed + 7)
    R["split_pooled"] = brep
    base = make_model(best, seed, **best_params[best]).fit(pf.iloc[btr], yB[btr])
    calib = IsotonicCalibrated.fit(base, pf.iloc[bva], yB[bva])
    p_raw = base.predict_proba(pf.iloc[bte])[:, 1]
    p_cal = calib.predict_proba(pf.iloc[bte])[:, 1]
    lo, hi, met_target = choose_thresholds(yB[bva], calib.predict_proba(pf.iloc[bva])[:, 1])
    unc = uncertainty_summary(yB[bte], p_cal, lo, hi)
    conf = np.maximum(p_cal, 1 - p_cal)
    wrong = (p_cal >= .5).astype(int) != yB[bte]
    dec = decide(p_cal, lo, hi)
    hc_before = int((wrong & (conf >= .9)).sum())
    hc_after = int((wrong & (conf >= .9) & (dec != -1)).sum())
    src = pool.source.values[bte]

    # Calibration curve & threshold sensitivity sweep for interactive UI charts
    cal_curve = []
    edges = np.linspace(0, 1, 11)
    for b_lo, b_hi in zip(edges[:-1], edges[1:]):
        m_raw = (p_raw >= b_lo) & ((p_raw < b_hi) if b_hi < 1 else (p_raw <= b_hi))
        m_cal = (p_cal >= b_lo) & ((p_cal < b_hi) if b_hi < 1 else (p_cal <= b_hi))
        cal_curve.append(dict(
            bin_mid=float((b_lo + b_hi) / 2),
            raw_pred=float(p_raw[m_raw].mean()) if m_raw.any() else None,
            raw_true=float(yB[bte][m_raw].mean()) if m_raw.any() else None,
            cal_pred=float(p_cal[m_cal].mean()) if m_cal.any() else None,
            cal_true=float(yB[bte][m_cal].mean()) if m_cal.any() else None,
            count_cal=int(m_cal.sum()),
        ))
    thr_sweep = [dict(lo=float(round(lv, 2)), **uncertainty_summary(yB[bte], p_cal, lv, hi))
                 for lv in np.arange(0.04, 0.32, 0.02)]

    R["final_model"] = dict(
        model=best, params=best_params[best], trained_on=trained_on, features=feat_cols,
        test_raw=metrics_from_proba(yB[bte], p_raw), test_calibrated=metrics_from_proba(yB[bte], p_cal),
        by_source={s: metrics_from_proba(yB[bte][src == s], p_cal[src == s]) for s in np.unique(src)},
        brier_raw=float(brier_score_loss(yB[bte], p_raw)), brier_calibrated=float(brier_score_loss(yB[bte], p_cal)),
        ece_raw=expected_calibration_error(yB[bte], p_raw), ece_calibrated=expected_calibration_error(yB[bte], p_cal),
        calibration_curve=cal_curve, threshold_sweep=thr_sweep,
        thresholds=dict(legit_below=lo, phishing_above=hi, targets_met=met_target),
        uncertainty_test=unc,
        no_abstain_fpr=metrics_from_proba(yB[bte], p_cal)["fpr"],
        high_conf_errors_before=hc_before, high_conf_errors_after=hc_after,
        uncertain_share_by_source={s: float((dec[src == s] == -1).mean()) for s in np.unique(src)})
    log(f"   test macro-F1 {R['final_model']['test_calibrated']['macro_f1']:.4f} | thresholds <= {lo} legit, >= {hi} phishing | "
        f"coverage {unc['coverage']:.3f} acc(decided) {unc['accuracy_decided']:.4f} | high-conf errors {hc_before}->{hc_after}")

    # ---------------------------------------------------------------- 8. SHAP + explanation stability
    log("9/10 SHAP explanations + explanation stability")
    import shap
    expl = shap.TreeExplainer(base)
    xs = rng.choice(bte, min(1500, len(bte)), replace=False)
    sv = shap_matrix(expl, pf.iloc[xs])
    gi = pd.Series(np.abs(sv).mean(0), index=feat_cols).sort_values(ascending=False)
    gi.to_csv(tabdir / "shap_global_importance.csv", header=["mean_abs_shap"])
    R["shap_global_top10"] = gi.head(10).round(4).to_dict()
    plt.figure()
    shap.summary_plot(sv, pf.iloc[xs], show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(figdir / "shap_summary.png", dpi=110, bbox_inches="tight")
    plt.close()
    plt.figure(figsize=(8, 6))
    gi.head(15).iloc[::-1].plot.barh(color="#4C72B0")
    plt.title("Global feature importance (mean |SHAP|)")
    plt.tight_layout()
    plt.savefig(figdir / "shap_global_bar.png", dpi=110)
    plt.close()

    ns = rng.choice(bte, min(300, len(bte)), replace=False)
    s_orig = shap_matrix(expl, pf.iloc[ns])
    p_orig = base.predict_proba(pf.iloc[ns])[:, 1]
    stab_rows = []
    for k in MUTATIONS:
        mu = [mutate_url(u, k, np.random.default_rng(seed + i)) for i, u in enumerate(pool.url.values[ns])]
        Xm = featurize(mu)[feat_cols]
        s_m = shap_matrix(expl, Xm)
        p_m = base.predict_proba(Xm)[:, 1]
        j5 = [topk_jaccard(a, b, 5) for a, b in zip(s_orig, s_m)]
        j3 = [topk_jaccard(a, b, 3) for a, b in zip(s_orig, s_m)]
        stab_rows.append(dict(mutation=k, jaccard_top3=float(np.mean(j3)), jaccard_top5=float(np.mean(j5)),
                              prediction_flip_rate=float(((p_orig >= .5) != (p_m >= .5)).mean()),
                              mean_abs_prob_change=float(np.abs(p_orig - p_m).mean())))
    STAB = pd.DataFrame(stab_rows)
    STAB.to_csv(tabdir / "explanation_stability.csv", index=False)
    R["explanation_stability"] = STAB.to_dict("records")
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=STAB, y="mutation", x="jaccard_top5", color="#55A868")
    plt.xlim(0, 1)
    plt.title("Explanation stability: top-5 SHAP Jaccard (1 = identical)")
    plt.tight_layout()
    plt.savefig(figdir / "explanation_stability.png", dpi=110)
    plt.close()

    # ---------------------------------------------------------------- 9. drift
    log("10/10 Concept-drift / distribution-shift analysis")
    R["drift"] = drift_analysis(args, best, best_params[best], feat_cols, fitted[best], P, XPf, yP, te, E, XEf, yE,
                                pool, pool_X, figdir, seed)

    # ---------------------------------------------------------------- save
    bundle = dict(model=base, calibrated=calib, features=feat_cols, lo=lo, hi=hi, model_name=best,
                  params=best_params[best], trained_on=trained_on)
    joblib.dump(bundle, out / "model_bundle.joblib", compress=3)
    size_mb = (out / "model_bundle.joblib").stat().st_size / 1e6
    R["model_bundle_mb"] = size_mb
    log(f"model_bundle.joblib = {size_mb:.1f} MB" + ("  (!! >90MB: too big for GitHub - prefer LightGBM/XGBoost)" if size_mb > 90 else ""))
    R["runtime_minutes"] = (time.time() - T0) / 60
    with open(out / "results.json", "w") as f:
        json.dump(jsonable(R), f, indent=2)
    write_summary(R, CMP, ROB, STAB, FS, out)
    write_model_card(R, out)
    log(f"DONE. See {out}/results_summary.md, {out}/model_card.md and {out}/figures/")


def load_sample(df, label, n=2):
    return df[df.label == label].url.head(n).str.slice(0, 60)


# ================================================================== drift
def detect(errors):
    try:
        from river import drift
    except Exception:
        return {"available": False}
    out = {"available": True}
    dets = {"ADWIN": drift.ADWIN(), "PageHinkley": drift.PageHinkley(min_instances=100, delta=0.005, threshold=15)}
    for nm, det in dets.items():
        idx = []
        for i, e in enumerate(errors):
            det.update(float(e))
            if det.drift_detected:
                idx.append(i)
        out[nm] = idx[:20]
        out[f"{nm}_n_detections"] = len(idx)
    return out


def sliding(y, p, window, step):
    rows = []
    for s in range(0, max(len(y) - window, 1), step):
        yy, pp = y[s:s + window], (p[s:s + window] >= .5).astype(int)
        rows.append(dict(start=s, accuracy=float((yy == pp).mean()), macro_f1=float(f1_score(yy, pp, average="macro", zero_division=0))))
    return pd.DataFrame(rows)


def drift_analysis(args, best, params, feat_cols, tuned_model, P, XPf, yP, te, E, XEf, yE, pool, pool_X, figdir, seed):
    res = {}
    rng = np.random.default_rng(seed)
    # --- (a) distribution-shift stream: LegitPhish test samples, then PhiUSIIL (NOT true temporal drift)
    if E is not None:
        a = rng.permutation(te)
        b = rng.permutation(len(E))
        y = np.concatenate([yP[a], yE[b]])
        p = np.concatenate([tuned_model.predict_proba(XPf.iloc[a])[:, 1], tuned_model.predict_proba(XEf.iloc[b])[:, 1]])
        err = ((p >= .5).astype(int) != y).astype(int)
        w = max(200, len(y) // 40)
        sw = sliding(y, p, w, w // 2)
        sw.to_csv(Path(figdir).parent / "tables" / "drift_shift_stream_windows.csv", index=False)
        det = detect(err)
        res["distribution_shift_stream"] = dict(
            note="Primary-test followed by external dataset. This is DISTRIBUTION SHIFT, not true temporal drift.",
            boundary_index=int(len(a)), window=w, detectors=det,
            accuracy_before=float(1 - err[:len(a)].mean()), accuracy_after=float(1 - err[len(a):].mean()))
        plt.figure(figsize=(10, 4))
        plt.plot(sw.start + w / 2, sw.macro_f1, label="macro-F1 (sliding window)")
        plt.axvline(len(a), color="k", ls="--", label="dataset boundary")
        for nm in ("ADWIN", "PageHinkley"):
            for i in det.get(nm, [])[:3]:
                plt.axvline(i, color="r" if nm == "ADWIN" else "orange", alpha=.4, ls=":")
        plt.legend()
        plt.title("Sliding-window performance on a distribution-shift stream (dotted = detector alarms)")
        plt.tight_layout()
        plt.savefig(Path(figdir) / "drift_shift_stream.png", dpi=110)
        plt.close()
    # --- (b) true temporal drift with PhishTank timestamps (optional)
    if args.phishtank and Path(args.phishtank).exists():
        pt = pd.read_csv(args.phishtank, low_memory=False)
        pt.columns = [c.lower() for c in pt.columns]
        tcol = next((c for c in ("submission_time", "verification_time", "date", "timestamp") if c in pt.columns), None)
        if tcol is None or "url" not in pt.columns:
            res["temporal"] = {"skipped": "PhishTank file needs 'url' and 'submission_time' columns"}
        else:
            pt["t"] = pd.to_datetime(pt[tcol], errors="coerce", utc=True)
            pt = pt.dropna(subset=["t", "url"]).drop_duplicates("url").sort_values("t")
            pt["url"] = pt.url.map(normalize_url)
            known = set(pool.url)
            pt = pt[~pt.url.isin(known)]
            if len(pt) > 30000:
                pt = pt.iloc[np.linspace(0, len(pt) - 1, 30000).astype(int)]
            n_chunks = 6
            chunk = np.array_split(np.arange(len(pt)), n_chunks)
            legit = pool[pool.label == 0].sample(min(len(pt), (pool.label == 0).sum()), random_state=seed)
            XL = pool_X.loc[legit.index, feat_cols]
            XPh = featurize(pt.url)[feat_cols]
            lchunks = np.array_split(rng.permutation(len(legit)), n_chunks)
            def part(ci):
                X = pd.concat([XPh.iloc[chunk[ci]], XL.iloc[lchunks[ci]]])
                y = np.r_[np.ones(len(chunk[ci])), np.zeros(len(lchunks[ci]))].astype(int)
                return X, y
            Xa, ya = zip(*[part(i) for i in range(2)])
            m = make_model(best, seed, **params).fit(pd.concat(Xa), np.concatenate(ya))
            per, errs = [], []
            for ci in range(2, n_chunks):
                X, y = part(ci)
                pr = m.predict_proba(X)[:, 1]
                mm = metrics_from_proba(y, pr)
                per.append(dict(chunk=ci, start=str(pt.t.iloc[chunk[ci][0]].date()), end=str(pt.t.iloc[chunk[ci][-1]].date()),
                                macro_f1=mm["macro_f1"], recall_phishing=mm["recall"], fpr=mm["fpr"]))
                o = rng.permutation(len(y))
                errs.extend(((pr[o] >= .5).astype(int) != y[o]).tolist())
            res["temporal"] = dict(
                note="Phishing = PhishTank in time order; legitimate URLs are sampled from the pool and are NOT time-ordered.",
                train_chunks=[0, 1], per_chunk=per, detectors=detect(errs))
            pd.DataFrame(per).to_csv(Path(figdir).parent / "tables" / "drift_temporal.csv", index=False)
            plt.figure(figsize=(8, 4))
            plt.plot([r["chunk"] for r in per], [r["macro_f1"] for r in per], marker="o", label="macro-F1")
            plt.plot([r["chunk"] for r in per], [r["recall_phishing"] for r in per], marker="s", label="phishing recall")
            plt.xlabel("chronological chunk (model trained on chunks 0-1)")
            plt.legend()
            plt.title("Temporal evaluation on PhishTank")
            plt.tight_layout()
            plt.savefig(Path(figdir) / "drift_temporal.png", dpi=110)
            plt.close()
    else:
        res["temporal"] = {"skipped": "no --phishtank file given; true temporal drift not evaluated (documented limitation)"}
    return res


# ================================================================== summary
def write_summary(R, CMP, ROB, STAB, FS, out):
    f = R["final_model"]
    L = ["# Results summary (auto-generated)\n"]
    L.append("## Data cleaning\n")
    L.append(pd.DataFrame(R["cleaning"]).drop(index=["top_legit_domains"], errors="ignore").to_markdown() + "\n")
    L.append(f"\n## Domain-disjoint split (LegitPhish)\n\n`{R['split_primary']}`\n")
    L.append("\n## Feature selection (LightGBM, domain-disjoint test)\n")
    L.append(FS.round(4).to_markdown(index=False) + "\n")
    L.append("\n## Model comparison (macro-F1 / ROC-AUC / FPR)\n")
    t = CMP[["model", "setting", "strategy", "macro_f1", "f1", "roc_auc", "pr_auc", "fpr", "fit_s", "pred_ms_per_1k"]].round(4)
    L.append(t.to_markdown(index=False) + "\n")
    L.append("\n## Robustness to URL mutations (change in macro-F1)\n")
    L.append(ROB.pivot(index="model", columns="mutation", values="delta_macro_f1").round(4).to_markdown() + "\n")
    L.append(f"\nMean change per mutation (worst first): `{R['worst_mutations_by_mean_delta']}`\n")
    L.append(f"\n## Model selection\n\n`{R['model_selection']}`\n")
    L.append(f"\n## Final model ({f['model']}, trained on {f['trained_on']})\n")
    L.append(f"- Calibrated test macro-F1: {f['test_calibrated']['macro_f1']:.4f}, ROC-AUC {f['test_calibrated']['roc_auc']:.4f}, FPR {f['test_calibrated']['fpr']:.4f}\n")
    L.append(f"- Brier raw -> calibrated: {f['brier_raw']:.4f} -> {f['brier_calibrated']:.4f}; ECE {f['ece_raw']:.4f} -> {f['ece_calibrated']:.4f}\n")
    L.append(f"- Uncertainty thresholds: {f['thresholds']}; test: {f['uncertainty_test']}\n")
    L.append(f"- High-confidence errors (confidence>=0.9): {f['high_conf_errors_before']} -> {f['high_conf_errors_after']} after abstention\n")
    L.append("\n## Explanation stability (SHAP top-K Jaccard under mutation)\n")
    L.append(STAB.round(4).to_markdown(index=False) + "\n")
    L.append(f"\n## Drift\n\n```\n{json.dumps(jsonable(R['drift']), indent=1)[:3500]}\n```\n")
    (out / "results_summary.md").write_text("\n".join(L), encoding="utf-8")


def write_model_card(R, out):
    f = R["final_model"]
    th = f["thresholds"]
    unc = f["uncertainty_test"]
    by_src = "\n".join(
        f"| `{s}` | {m['n']:,} | {m['accuracy']:.4f} | {m['fpr']:.4f} | {m['macro_f1'] if not np.isnan(m['macro_f1']) else 'n/a'} |"
        for s, m in f["by_source"].items()
    )
    pre_pool = R.get("benign_paths_fpr_before_pooling")
    pre_str = f"- Benign-paths FPR **before** pooling (`{f['model']}` trained on LegitPhish only): `{pre_pool:.4f}`\n" if pre_pool is not None else ""
    card = f"""# Model Card: Adaptive & Explainable Phishing URL Detector

## 1. Model Details
- **Selected architecture:** `{f['model']}` (selected via `0.4 * domain-disjoint F1 + 0.4 * cross-dataset F1 + 0.2 * adversarial mutation F1` across tree models)
- **Hyperparameters:** `{f['params']}`
- **Calibration:** Isotonic Regression fitted on a held-out domain-disjoint validation split
- **Feature set:** {len(f['features'])} offline URL lexical, brand-spoofing, and static Tranco reputation features (scheme and `www.` stripped)
- **Training pool:** {f['trained_on']}

## 2. Intended Use & Decision Policy
- **Primary use:** Decision-support triage for suspicious URLs via calibrated probability, SHAP local explanations, and structural red flags.
- **3-way uncertainty rule:**
  - `p <= {th['legit_below']:.2f}` -> **Legitimate**
  - `p >= {th['phishing_above']:.2f}` -> **Phishing**
  - `{th['legit_below']:.2f} < p < {th['phishing_above']:.2f}` -> **Uncertain - Requires Further Review**
- **Out-of-scope:** Autonomous blocking without human review, post-compromise payload inspection, or guaranteeing a URL's safety.

## 3. Held-Out Domain-Disjoint Performance (Pooled Test Set)
- **Calibrated Macro-F1:** `{f['test_calibrated']['macro_f1']:.4f}` | **ROC-AUC:** `{f['test_calibrated']['roc_auc']:.4f}` | **PR-AUC:** `{f['test_calibrated']['pr_auc']:.4f}` | **FPR:** `{f['test_calibrated']['fpr']:.4f}`
- **Calibration:** Brier `{f['brier_raw']:.4f} -> {f['brier_calibrated']:.4f}` | ECE `{f['ece_raw']:.4f} -> {f['ece_calibrated']:.4f}`
- **Abstention summary:** Coverage `{unc['coverage']:.1%}`, Decided Accuracy `{unc['accuracy_decided']:.4f}`, High-Confidence Errors (`>= 0.90`): `{f['high_conf_errors_before']} -> {f['high_conf_errors_after']}`
{pre_str}
### Per-Source Held-Out Breakdown
| Source | Test Rows | Accuracy | FPR | Macro-F1 |
|---|---:|---:|---:|---:|
{by_src}

## 4. Known Limitations & Risks
- **URL-string boundary:** Predictions use offline URL syntax and a static Tranco Top-1M snapshot (multi-tenant cloud/free hosts excluded from Tranco trust). Sophisticated phishing on clean-looking compromised domains may evade URL-only features.
- **Adversarial mutations:** Offline URL mutations assume label preservation and degrade performance on obfuscated paths/character substitutions.
- **Temporal drift:** PhishTank temporal evaluation orders phishing URLs chronologically against non-time-ordered legitimate samples; production deployments should monitor rolling accuracy with ADWIN/Page-Hinkley and retrain only after validation.
"""
    (out / "model_card.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
