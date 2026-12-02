"""Dataset loading / cleaning, domain-disjoint splits and evaluation metrics.

Internal label convention everywhere in this project: 1 = PHISHING, 0 = LEGITIMATE.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from .features import normalize_url, registered_domain, _host

# Source label conventions (verify against the dataset pages!).
#   LegitPhish (Mendeley): ClassLabel  1 = legitimate, 0 = phishing
#   PhiUSIIL   (UCI)     : label       1 = legitimate, 0 = phishing
DATASETS = {
    "legitphish": dict(pattern="*legitphish*.csv", labels=["ClassLabel", "label", "Label", "class"], legit_value=1),
    "phiusiil": dict(pattern="*phiusiil*.csv", labels=["label", "Label", "ClassLabel"], legit_value=1),
    "benign_paths": dict(pattern="*benign_paths*.csv", labels=["label", "Label", "ClassLabel"], legit_value=1),
}
_LEGIT_TOKENS = {"legitimate", "legit", "benign", "good", "safe"}
_PHISH_TOKENS = {"phishing", "phish", "malicious", "bad", "malware", "defacement"}


def find_file(data_dir, key):
    hits = sorted(Path(data_dir).glob(DATASETS[key]["pattern"]))
    if not hits:  # case-insensitive fallback
        hits = [p for p in Path(data_dir).glob("*.csv") if key in p.name.lower()]
    return hits[0] if hits else None


def load_raw(path, key):
    """Read a CSV and return DataFrame[url, label(1=phish), source]."""
    cfg = DATASETS[key]
    df = pd.read_csv(path, low_memory=False, encoding_errors="replace")
    cols = {c.lower(): c for c in df.columns}
    if "url" not in cols:
        raise ValueError(f"{path}: no 'URL' column found. Columns: {list(df.columns)[:12]}")
    lab = next((c for c in cfg["labels"] if c in df.columns), None) or \
        next((cols[c.lower()] for c in cfg["labels"] if c.lower() in cols), None)
    if lab is None:
        raise ValueError(f"{path}: no label column among {cfg['labels']}. Columns: {list(df.columns)}")
    raw = df[lab]
    if pd.api.types.is_numeric_dtype(raw):
        y = (raw != cfg["legit_value"]).astype(float)
        y[raw.isna()] = np.nan
    else:
        s = raw.astype(str).str.strip().str.lower()
        y = pd.Series(np.nan, index=df.index)
        y[s.isin(_LEGIT_TOKENS)] = 0.0
        y[s.isin(_PHISH_TOKENS)] = 1.0
        if y.isna().all():  # numeric strings
            y = (pd.to_numeric(s, errors="coerce") != cfg["legit_value"]).astype(float)
    out = pd.DataFrame({"url": df[cols["url"]], "label": y, "source": key})
    return out


def clean(df, name="dataset", max_rows=None, seed=42):
    """Document-and-drop cleaning. Returns (clean_df, report_dict)."""
    rep = {"name": name, "rows_raw": int(len(df))}
    df = df.dropna(subset=["url", "label"]).copy()
    rep["dropped_missing"] = rep["rows_raw"] - len(df)
    df["url"] = df["url"].map(normalize_url)
    n0 = len(df)
    df = df[df["url"].str.len().between(8, 2000)]
    df = df[df["url"].map(lambda u: len(_host(u)) >= 3)]
    rep["dropped_invalid"] = int(n0 - len(df))
    # URLs that appear with conflicting labels are unreliable -> drop all copies
    conflict = df.groupby("url")["label"].nunique()
    bad = set(conflict[conflict > 1].index)
    rep["dropped_label_conflicts"] = int(df["url"].isin(bad).sum())
    df = df[~df["url"].isin(bad)]
    n1 = len(df)
    df = df.drop_duplicates(subset="url")
    rep["dropped_exact_duplicates"] = int(n1 - len(df))
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
        rep["subsampled_to"] = int(max_rows)
    df["label"] = df["label"].astype(int)
    df["domain"] = df["url"].map(registered_domain)
    df = df.reset_index(drop=True)
    rep["rows_clean"] = int(len(df))
    rep["phishing"] = int((df.label == 1).sum())
    rep["legitimate"] = int((df.label == 0).sum())
    rep["unique_domains"] = int(df.domain.nunique())
    rep["unique_domains_phishing"] = int(df[df.label == 1].domain.nunique())
    rep["unique_domains_legitimate"] = int(df[df.label == 0].domain.nunique())
    top = df[df.label == 0].domain.value_counts(normalize=True)
    rep["top_legit_domain_share"] = float(top.iloc[0]) if len(top) else None
    rep["top_legit_domains"] = top.head(5).round(4).to_dict()
    return df, rep


MIN_DOMAINS = 20  # a class with fewer registered domains than this cannot be split by domain


def class_domain_counts(df):
    return {c: int(df.loc[df.label == c, "domain"].nunique()) for c in (0, 1)}


def group_ids(df, min_domains=MIN_DOMAINS):
    """CV groups = registered domain, except classes with too few domains (-> one group per row)."""
    ndom = class_domain_counts(df)
    g = df["domain"].astype(str).values.copy()
    for c in (0, 1):
        if ndom[c] < min_domains:
            m = (df.label.values == c)
            g[m] = np.array([f"row{i}" for i in np.where(m)[0]])
    return g


def domain_disjoint_split(df, test_frac=0.2, seed=42, min_domains=MIN_DOMAINS, return_info=False):
    """Split so that NO registered domain appears on both sides -- for every class that has at
    least `min_domains` domains. A class with fewer domains (e.g. LegitPhish's legitimate class =
    Wikipedia + Stack Overflow) cannot be split by domain, so it is split at ROW level and this
    is reported in `info['row_level_classes']`.  Returns (train_idx, test_idx[, info]).
    """
    rng = np.random.default_rng(seed)
    y, ndom = df.label.values, class_domain_counts(df)
    row_level = [c for c in (0, 1) if ndom[c] < min_domains]
    dd_classes = [c for c in (0, 1) if c not in row_level]
    test_mask = np.zeros(len(df), dtype=bool)
    for c in row_level:
        idx = np.where(y == c)[0]
        k = int(round(test_frac * len(idx)))
        if k:
            test_mask[rng.choice(idx, k, replace=False)] = True
    if dd_classes:
        sub = df[df.label.isin(dd_classes)]
        ct = pd.crosstab(sub.domain, sub.label).reindex(columns=[0, 1], fill_value=0)
        target = {c: test_frac * int(ct[c].sum()) for c in dd_classes}
        got = {0: 0, 1: 0}
        test_domains = set()
        order = rng.permutation(len(ct))
        for i in order:
            counts = {0: int(ct.iloc[i, 0]), 1: int(ct.iloc[i, 1])}
            classes = [c for c in dd_classes if counts[c] > 0]
            if any(got[c] < target[c] for c in classes):
                test_domains.add(ct.index[i])
                for c in dd_classes:
                    got[c] += counts[c]
        test_mask |= (df.label.isin(dd_classes) & df.domain.isin(test_domains)).values
    tr, te = np.where(~test_mask)[0], np.where(test_mask)[0]
    if return_info:
        dd_dom_tr = set(df.iloc[tr][df.iloc[tr].label.isin(dd_classes)].domain)
        dd_dom_te = set(df.iloc[te][df.iloc[te].label.isin(dd_classes)].domain)
        return tr, te, dict(row_level_classes=row_level, domains_per_class=ndom,
                            domain_overlap_dd_classes=len(dd_dom_tr & dd_dom_te))
    return tr, te


def metrics_from_proba(y, p, thr=0.5):
    y = np.asarray(y)
    pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = dict(
        n=int(len(y)),
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        macro_f1=f1_score(y, pred, average="macro", zero_division=0),
        fpr=fp / (fp + tn) if (fp + tn) else float("nan"),
    )
    try:
        out["roc_auc"] = roc_auc_score(y, p)
        out["pr_auc"] = average_precision_score(y, p)
    except ValueError:
        out["roc_auc"] = out["pr_auc"] = float("nan")
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}
