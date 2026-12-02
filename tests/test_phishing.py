"""Automated test suite for URL feature engineering, data splitting, calibration, and SHAP helpers."""
import numpy as np
import pandas as pd
import pytest

from phishing.data import clean, domain_disjoint_split, metrics_from_proba
from phishing.features import (
    FEATURE_NAMES,
    MUTATIONS,
    analyze_url_anatomy,
    extract_features,
    featurize,
    mutate_url,
    registered_domain,
    suspicious_characteristics,
)
from phishing.models import (
    IsotonicCalibrated,
    choose_thresholds,
    decide,
    make_model,
    shap_matrix,
    topk_jaccard,
    uncertainty_summary,
)


def test_scheme_and_www_invariance():
    f1 = extract_features("amazon.com")
    f2 = extract_features("https://amazon.com")
    f3 = extract_features("https://www.amazon.com")
    f4 = extract_features("http://www.amazon.com")
    assert f1 == f2 == f3 == f4


def test_feature_vector_completeness():
    df = featurize(["https://example.com/path?a=1", "http://192.168.1.1:8080/login.php"])
    assert list(df.columns) == FEATURE_NAMES
    assert df.shape == (2, len(FEATURE_NAMES))
    assert not df.isna().any().any()


def test_cybersecurity_signals():
    spoof = extract_features("http://paypal-secure.login-check.xyz/auth")
    assert spoof["brand_in_subdomain"] == 1
    assert spoof["brand_mismatch"] == 1
    assert spoof["susp_tld"] == 1

    typo = extract_features("https://www.paypa1.com/signin")
    assert typo["typosquat_hit"] == 1
    assert typo["brand_mismatch"] == 1

    puny = extract_features("https://xn--pple-43d.com/login")
    assert puny["has_punycode"] == 1

    cloud = extract_features("https://s3.amazonaws.com/phish-bucket/login.html")
    assert cloud["is_cloud_or_free_host"] == 1
    assert cloud["tranco_score"] == 0.0

    flags = suspicious_characteristics("http://192.168.0.1:8080/verify/paypal.exe")
    assert any("IP" in fl for fl in flags)
    assert any("executable" in fl for fl in flags)


def test_mutations_and_anatomy():
    rng = np.random.default_rng(7)
    base = "https://example.org/products/item?id=5"
    for m in MUTATIONS:
        mut = mutate_url(base, m, rng)
        assert isinstance(mut, str) and len(mut) > 10
        if m != "subdomain_insertion":
            assert registered_domain(mut) == "example.org"

    anat = analyze_url_anatomy("https://docs.python.org/3/library/ssl.html")
    assert anat["registered_domain"] == "python.org"
    assert anat["subdomain"] == "docs"
    assert anat["domain_label"] == "python"
    assert anat["tld"] == "org"


def test_clean_and_domain_disjoint_split():
    rows = []
    for i in range(30):
        rows.append({"url": f"https://legit{i}.com/home", "label": 0, "source": "t"})
        rows.append({"url": f"https://legit{i}.com/about", "label": 0, "source": "t"})
        rows.append({"url": f"http://phish{i}.xyz/login", "label": 1, "source": "t"})
        rows.append({"url": f"http://phish{i}.xyz/verify", "label": 1, "source": "t"})
    # Add duplicate + conflicting URL + invalid short URL
    rows.append({"url": "https://legit0.com/home", "label": 0, "source": "t"})
    rows.append({"url": "https://conflict.com/a", "label": 0, "source": "t"})
    rows.append({"url": "https://conflict.com/a", "label": 1, "source": "t"})
    rows.append({"url": "http://x", "label": 1, "source": "t"})

    raw = pd.DataFrame(rows)
    cdf, rep = clean(raw, "test")
    assert rep["dropped_label_conflicts"] == 2
    assert rep["dropped_exact_duplicates"] == 1
    assert rep["dropped_invalid"] == 1

    tr, te, info = domain_disjoint_split(cdf, test_frac=0.25, seed=42, return_info=True)
    assert info["domain_overlap_dd_classes"] == 0
    assert info["row_level_classes"] == []
    assert len(set(cdf.iloc[tr].domain) & set(cdf.iloc[te].domain)) == 0


def test_calibration_uncertainty_and_shap():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(200, 6)), columns=[f"f{i}" for i in range(6)])
    y = (X["f0"] + 0.5 * X["f1"] > 0).astype(int).values
    m = make_model("DecisionTree", seed=42, max_depth=4).fit(X.iloc[:120], y[:120])
    cal = IsotonicCalibrated.fit(m, X.iloc[120:160], y[120:160])
    probs = cal.predict_proba(X.iloc[160:])
    assert probs.shape == (40, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    lo, hi, _ = choose_thresholds(y[120:160], cal.predict_proba(X.iloc[120:160])[:, 1])
    assert 0.0 < lo < hi < 1.0
    dec = decide([0.01, 0.50, 0.99], 0.1, 0.9)
    assert dec.tolist() == [0, -1, 1]

    u = uncertainty_summary(y[160:], probs[:, 1], lo, hi)
    assert 0.0 <= u["coverage"] <= 1.0

    import shap
    sv = shap_matrix(shap.TreeExplainer(m), X.iloc[:5])
    assert sv.shape == (5, 6)
    assert topk_jaccard(np.array([5, 4, 3, 2, 1, 0]), np.array([5, 4, 3, 0, 0, 0]), k=3) == 1.0
    assert topk_jaccard(np.array([5, 4, 0, 0, 0, 0]), np.array([0, 0, 0, 0, 4, 5]), k=2) == 0.0

    met = metrics_from_proba(y[160:], probs[:, 1])
    assert 0.0 <= met["macro_f1"] <= 1.0
