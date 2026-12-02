"""PhishGuard — Phishing URL Scanner & Threat Intelligence Web App.

    streamlit run app.py
"""
import html
import json
import os
from pathlib import Path
from textwrap import dedent

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from phishing.features import (
    MUTATIONS,
    analyze_url_anatomy,
    extract_features,
    featurize,
    mutate_url,
    suspicious_characteristics,
)
from phishing.intel import inspect_live_host
from phishing.models import decide, shap_matrix, topk_jaccard

ART = Path(os.environ.get("ARTIFACTS_DIR", Path(__file__).resolve().parent / "artifacts"))
st.set_page_config(
    page_title="PhishGuard · URL Threat Scanner",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------ website styling (0-indented for CommonMark)
st.markdown(
    dedent(
        """
        <style>
        /* Hide default Streamlit sidebar/chrome so page reads as a standalone web app */
        [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stAppDeployButton"], footer { display: none !important; }
        header[data-testid="stHeader"] { background: transparent !important; }
        .stMainBlockContainer, .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 3rem !important;
            max-width: 1120px !important;
        }
        .nav-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            font-size: 1.25rem;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.02em;
            padding-top: 0.2rem;
        }
        .nav-pill {
            font-size: 0.72rem;
            font-weight: 600;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.30);
            border-radius: 999px;
            padding: 0.15rem 0.55rem;
        }
        .web-hero {
            text-align: center;
            padding: 1.75rem 1rem 1.25rem 1rem;
            margin-top: 0.25rem;
        }
        .web-hero h1 {
            font-size: 2.35rem;
            font-weight: 800;
            color: #f8fafc;
            letter-spacing: -0.03em;
            margin: 0 0 0.55rem 0;
        }
        .web-hero p {
            font-size: 1.02rem;
            color: #94a3b8;
            max-width: 640px;
            margin: 0 auto;
        }
        .verdict-shell {
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            border: 1px solid;
            margin: 1rem 0 1.25rem 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }
        .verdict-title { font-size: 1.35rem; font-weight: 700; margin: 0; }
        .verdict-sub { font-size: 0.92rem; color: #cbd5e1; margin-top: 0.25rem; }
        .risk-chip {
            text-align: right;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.55rem 0.95rem;
        }
        .risk-chip-num { font-size: 1.35rem; font-weight: 700; color: #f8fafc; }
        .risk-chip-lbl { font-size: 0.74rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
        .panel-box {
            background: rgba(17, 24, 39, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
        }
        .panel-title { font-size: 1rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.65rem; }
        .kv-row {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.45rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            font-size: 0.89rem;
        }
        .kv-row:last-child { border-bottom: none; }
        .kv-key { color: #94a3b8; white-space: nowrap; }
        .kv-val {
            color: #f1f5f9;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.84rem;
            text-align: right;
            overflow-wrap: anywhere;
        }
        .check-item { padding: 0.34rem 0; font-size: 0.91rem; color: #e2e8f0; }
        .site-footer {
            text-align: center;
            color: #64748b;
            font-size: 0.82rem;
            margin-top: 2.5rem;
            padding-top: 1.2rem;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
        }
        .section-lead { color: #94a3b8; font-size: 0.91rem; margin-top: -0.35rem; margin-bottom: 0.9rem; }
        </style>
        """
    ).strip(),
    unsafe_allow_html=True,
)


def style_fig(fig, height=340):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.58)",
        font=dict(color="#e2e8f0", size=12),
        height=height,
        margin=dict(t=44, b=28, l=24, r=20),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.25)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.25)")
    return fig


@st.cache_resource
def load_bundle():
    return joblib.load(ART / "model_bundle.joblib")


@st.cache_resource
def load_explainer():
    import shap
    return shap.TreeExplainer(load_bundle()["model"])


@st.cache_data
def load_results():
    with open(ART / "results.json") as f:
        return json.load(f)


def table(name):
    p = ART / "tables" / name
    return pd.read_csv(p) if p.exists() else None


def image(name, caption=None):
    p = ART / "figures" / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")


if not (ART / "model_bundle.joblib").exists():
    st.error(f"No trained model found in `{ART}/`. Run `python run_pipeline.py --data-dir data` first.")
    st.stop()

B, R = load_bundle(), load_results()
FEATS, BASE_LO, BASE_HI = B["features"], B["lo"], B["hi"]
LABELS = {0: "Safe / Legitimate", 1: "Phishing Detected", -1: "Suspicious — Needs Review"}
COLORS = {0: "#22c55e", 1: "#ef4444", -1: "#f59e0b"}
BANNER_STYLE = {
    0: ("rgba(34, 197, 94, 0.12)", "rgba(34, 197, 94, 0.40)"),
    1: ("rgba(239, 68, 68, 0.14)", "rgba(239, 68, 68, 0.45)"),
    -1: ("rgba(245, 158, 11, 0.12)", "rgba(245, 158, 11, 0.42)"),
}
MUTATION_LABELS = {
    "subdomain_insertion": "Subdomain Insertion",
    "path_modification": "Path Append",
    "query_param_modification": "Tracking Query Params",
    "url_encoding": "Percent Encoding",
    "char_substitution": "Leetspeak Substitution",
    "irrelevant_components": "Session ID & Fragment",
}
STRATEGY_LABELS = {
    "random_split": "Random Split (Optimistic)",
    "domain_disjoint": "Domain-Disjoint (LegitPhish)",
    "cross_dataset_A_to_B": "Cross-Dataset (LegitPhish → PhiUSIIL)",
    "cross_dataset_B_to_A": "Cross-Dataset (PhiUSIIL → LegitPhish)",
    "domain_disjoint_PhiUSIIL": "Domain-Disjoint (PhiUSIIL)",
}


def score(urls):
    X = featurize(urls)[FEATS]
    return X, B["calibrated"].predict_proba(X)[:, 1]


def render_kv_panel(title, rows):
    items = "".join(
        f"<div class='kv-row'><span class='kv-key'>{html.escape(str(k))}</span>"
        f"<span class='kv-val'>{html.escape(str(v))}</span></div>"
        for k, v in rows
    )
    st.markdown(
        f"<div class='panel-box'><div class='panel-title'>{html.escape(title)}</div>{items}</div>",
        unsafe_allow_html=True,
    )


def security_checklist(url, anat):
    f = extract_features(url)
    checks = [
        (not f["has_ip"], "Uses a domain name rather than a raw IP address", "Host is a raw IP address"),
        (not f["brand_mismatch"] and not f["typosquat_hit"], "No brand impersonation or typosquatting detected", "Possible brand spoofing or typosquatting"),
        (not f["has_punycode"], "No punycode homograph characters (xn--)", "Contains punycode ('xn--')"),
        (not f["is_cloud_or_free_host"], "Dedicated domain (not free/multi-tenant hosting)", "Hosted on multi-tenant/free hosting often abused"),
        (not f["susp_tld"], "Standard top-level domain", "High-risk / frequently abused TLD"),
        (not f["susp_file_extension"], "Does not point to an executable or archive payload", "Points to executable/archive file"),
    ]
    return checks


# ------------------------------------------------------------------ Top Navigation Bar + Settings Popover
nav_l, nav_r = st.columns([4, 1.1])
with nav_l:
    st.markdown(
        dedent(
            """
            <div class="nav-brand">
            <span>🛡️ PhishGuard</span>
            <span class="nav-pill">URL Threat Intelligence</span>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )

with nav_r:
    with st.popover("⚙️ Settings", width="stretch"):
        st.markdown("**Display Options**")
        show_summary = st.toggle("Show model performance summary", value=False)
        show_xai = st.toggle("Show technical XAI (SHAP & features)", value=False)
        show_research = st.toggle("Show research & drift analytics", value=False)
        st.divider()
        st.markdown("**Scan Behavior**")
        run_live = st.toggle("Run live DNS & TLS check", value=False, help="Performs a lightweight port-443 handshake; never downloads page content.")
        mode_preset = st.radio(
            "Detection sensitivity",
            [
                f"Strict (≤ {BASE_LO:.2f} / ≥ {BASE_HI:.2f})",
                "Balanced (≤ 0.15 / ≥ 0.85)",
                "Standard binary (0.50)",
            ],
        )

if mode_preset.startswith("Strict"):
    LO, HI = BASE_LO, BASE_HI
elif mode_preset.startswith("Balanced"):
    LO, HI = 0.15, 0.85
else:
    LO, HI = 0.50, 0.50

# Optional summary bar — hidden until enabled in Settings
if show_summary:
    fm = R["final_model"]["test_calibrated"]
    st.caption(f"Active Model: **{B['model_name']}** · {len(FEATS)} features · {B['trained_on']}")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Held-Out Macro-F1", f"{fm['macro_f1']:.3f}")
    s2.metric("False Positive Rate", f"{fm['fpr']:.3f}")
    s3.metric("ROC-AUC", f"{fm['roc_auc']:.3f}")
    s4.metric("Decided Accuracy", f"{R['final_model']['uncertainty_test']['accuracy_decided']:.3f}")

# ------------------------------------------------------------------ Centered Website Hero & Search Bar
st.markdown(
    dedent(
        """
        <div class="web-hero">
        <h1>Check any link before you click.</h1>
        <p>Instant URL threat screening using lexical security checks, brand-spoofing detection, and offline domain reputation.</p>
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)

if "active_url" not in st.session_state:
    st.session_state["active_url"] = ""
if "url_input" not in st.session_state:
    st.session_state["url_input"] = ""

scan_mode = st.radio("Scan mode", ["Single URL", "Bulk CSV Scan"], horizontal=True, label_visibility="collapsed")

if scan_mode == "Single URL":
    with st.form("scan_form", clear_on_submit=False):
        in_col, btn_col = st.columns([4.5, 1.1])
        typed_url = in_col.text_input(
            "URL",
            key="url_input",
            label_visibility="collapsed",
            placeholder="Paste a URL or domain to scan (e.g. amazon.com or http://paypal-secure.login-check.xyz/auth)",
        )
        submitted = btn_col.form_submit_button("Scan URL", type="primary", width="stretch")
    if submitted:
        st.session_state["active_url"] = typed_url.strip()

    # Clean inline example chips
    def _pick_sample(su):
        st.session_state["active_url"] = su
        st.session_state["url_input"] = su

    st.caption("Try an example:")
    samples = [
        ("amazon.com", "amazon.com"),
        ("amazon product", "https://www.amazon.com/dp/B000"),
        ("wikipedia.org", "https://en.wikipedia.org/wiki/Python_(programming_language)"),
        ("paypal spoof (.xyz)", "http://paypal-secure.login-check.xyz/auth/verify.php"),
        ("paypa1 typosquat", "https://www.paypa1.com/signin"),
        ("raw IP malware", "http://117.222.115.184:57267/Mozi.m"),
    ]
    scols = st.columns(len(samples))
    for i, (lbl, su) in enumerate(samples):
        scols[i].button(lbl, key=f"sample_{i}", width="stretch", on_click=_pick_sample, args=(su,))

    url = st.session_state["active_url"]
    if url:
        X, p_arr = score([url])
        p = float(p_arr[0])
        d = int(decide([p], LO, HI)[0])
        anat = analyze_url_anatomy(url)
        flags = suspicious_characteristics(url)
        risk = "High" if p >= HI else ("Moderate" if p > LO else "Low")
        bg, border = BANNER_STYLE[d]
        verdict_note = (
            "No phishing indicators detected in URL structure or reputation."
            if d == 0 else (
                "High-confidence phishing or malicious URL indicators detected."
                if d == 1 else "URL falls in the review zone — verify the domain manually before proceeding."
            )
        )

        st.markdown(
            dedent(
                f"""
                <div class="verdict-shell" style="background:{bg}; border-color:{border};">
                  <div>
                    <div class="verdict-title" style="color:{COLORS[d]};">{LABELS[d]}</div>
                    <div class="verdict-sub">{verdict_note} &nbsp;·&nbsp; <code>{html.escape(anat['normalized_url'])}</code></div>
                  </div>
                  <div class="risk-chip">
                    <div class="risk-chip-num">{p:.1%}</div>
                    <div class="risk-chip-lbl">{risk} Risk</div>
                  </div>
                </div>
                """
            ).strip(),
            unsafe_allow_html=True,
        )

        c_left, c_right = st.columns([1.1, 1.0], gap="large")
        with c_left:
            checks = security_checklist(url, anat)
            check_html = "".join(
                f"<div class='check-item'>{'✅ ' + html.escape(ok_txt) if ok else '⚠️ ' + html.escape(bad_txt)}</div>"
                for ok, ok_txt, bad_txt in checks
            )
            if flags:
                extra = "".join(f"<div class='check-item'>🚩 {html.escape(fl)}</div>" for fl in flags[:4])
                check_html += extra
            st.markdown(
                f"<div class='panel-box'><div class='panel-title'>Security Checks</div>{check_html}</div>",
                unsafe_allow_html=True,
            )

        with c_right:
            tranco_txt = f"Top #{anat['tranco_rank']:,} globally" if anat["tranco_rank"] else "Not in Top 1M"
            if anat["is_multi_tenant"]:
                tranco_txt += " (shared hosting)"
            kv_rows = [
                ("Domain", anat["registered_domain"]),
                ("Subdomain", anat["subdomain"]),
                ("Path", anat["path"]),
                ("Domain Reputation", tranco_txt),
            ]
            if run_live:
                with st.spinner("Checking DNS & TLS…"):
                    intel = inspect_live_host(url)
                dns_str = ", ".join(intel["ip_addresses"][:2]) if intel["dns_resolved"] else "Unresolved"
                tls_str = (
                    f"Valid ({intel['tls_days_remaining']}d left)"
                    if intel["tls_available"] else (intel["error"] or "Unavailable")
                )
                kv_rows.extend([("DNS IP", dns_str), ("TLS Certificate", tls_str)])
            render_kv_panel("Domain & URL Summary", kv_rows)

        # Technical XAI (hidden unless enabled in Settings)
        if show_xai:
            st.divider()
            st.markdown("### Technical Explainability (XAI)")
            x_l, x_r = st.columns([1.0, 1.25], gap="large")
            with x_l:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=p * 100,
                    number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
                    title={"text": "Calibrated Risk Score", "font": {"size": 14, "color": "#cbd5e1"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                        "bar": {"color": COLORS[d]},
                        "bgcolor": "rgba(15,23,42,0.7)",
                        "steps": [
                            {"range": [0, LO * 100], "color": "rgba(34,197,94,0.22)"},
                            {"range": [LO * 100, HI * 100], "color": "rgba(245,158,11,0.22)"},
                            {"range": [HI * 100, 100], "color": "rgba(239,68,68,0.22)"},
                        ],
                    },
                ))
                style_fig(gauge, height=230).update_layout(margin=dict(t=40, b=10, l=24, r=24))
                st.plotly_chart(gauge, width="stretch")

                audit_json = json.dumps({
                    "url": url,
                    "model": B["model_name"],
                    "calibrated_probability": round(p, 6),
                    "verdict": LABELS[d],
                    "risk_tier": risk,
                    "anatomy": anat,
                    "red_flags": flags,
                }, indent=2)
                st.download_button("Export Audit Report (JSON)", audit_json, "url_audit_report.json", "application/json")

            with x_r:
                expl = load_explainer()
                sv = shap_matrix(expl, X)[0]
                top = pd.DataFrame({"feature": FEATS, "shap": sv, "value": X.iloc[0].values})
                top = top.reindex(top.shap.abs().sort_values(ascending=False).index).head(10).iloc[::-1]
                fig_shap = go.Figure(go.Bar(
                    x=top.shap,
                    y=[f"{a} ({v:.2f})" for a, v in zip(top.feature, top.value)],
                    orientation="h",
                    marker_color=["#ef4444" if s > 0 else "#22c55e" for s in top.shap],
                ))
                style_fig(fig_shap, height=320).update_layout(
                    title="Local SHAP Feature Drivers",
                    margin=dict(t=36, b=28, l=10, r=16),
                    xaxis_title="SHAP contribution (log-odds impact)",
                )
                st.plotly_chart(fig_shap, width="stretch")

            with st.expander("Stress-test this URL with adversarial mutations"):
                lab_rows = []
                for i, mkind in enumerate(MUTATIONS):
                    mu = mutate_url(url, mkind, np.random.default_rng(42 + i))
                    Xm, pm_arr = score([mu])
                    pm = float(pm_arr[0])
                    dm = int(decide([pm], LO, HI)[0])
                    svm = shap_matrix(expl, Xm)[0]
                    lab_rows.append({
                        "Mutation": MUTATION_LABELS.get(mkind, mkind),
                        "Mutated URL": mu,
                        "Before": f"{p:.1%}",
                        "After": f"{pm:.1%}",
                        "Shift": f"{pm - p:+.1%}",
                        "Verdict": "Uncertain" if dm == -1 else LABELS[dm],
                        "SHAP Overlap": f"{topk_jaccard(sv, svm, 5):.0%}",
                    })
                st.dataframe(pd.DataFrame(lab_rows), hide_index=True, width="stretch")

            with st.expander("Inspect all 42 extracted URL features"):
                all_f = featurize([url]).T.rename(columns={0: "Value"})
                all_f.index.name = "Feature"
                st.dataframe(all_f, width="stretch")

else:
    up = st.file_uploader("Upload a CSV with a `url` column (up to 20,000 URLs)", type="csv")
    if up:
        df = pd.read_csv(up)
        col = next((c for c in df.columns if c.lower() == "url"), None)
        if col is None:
            st.error("No 'url' column found in uploaded CSV.")
        else:
            urls = df[col].astype(str).head(20000).tolist()
            _, p = score(urls)
            d = decide(p, LO, HI)
            res = pd.DataFrame({
                "URL": urls,
                "Risk Score": np.round(p, 4),
                "Verdict": [LABELS[int(x)] for x in d],
            })
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("URLs Scanned", f"{len(res):,}")
            k2.metric("Phishing", f"{(d == 1).sum():,}")
            k3.metric("Safe", f"{(d == 0).sum():,}")
            k4.metric("Review", f"{(d == -1).sum():,}")
            st.dataframe(res, hide_index=True, width="stretch")
            st.download_button("Download Results (CSV)", res.to_csv(index=False), "scan_results.csv")

# ------------------------------------------------------------------ Research & Drift Analytics (hidden unless enabled in Settings)
if show_research:
    st.divider()
    st.markdown("## Research & Evaluation Analytics")
    r_tab1, r_tab2, r_tab3 = st.tabs([
        "Generalization & Features",
        "Robustness & Calibration",
        "Drift & Model Card",
    ])

    with r_tab1:
        cmp = pd.DataFrame(R["model_comparison"])
        cmp["Protocol"] = cmp["strategy"].map(lambda s: STRATEGY_LABELS.get(s, s))
        avail_strats = sorted(cmp["strategy"].unique())
        default_strats = [s for s in ["random_split", "domain_disjoint", "cross_dataset_A_to_B", "cross_dataset_B_to_A", "domain_disjoint_PhiUSIIL"] if s in avail_strats]
        strat = st.multiselect("Protocols to compare", avail_strats, default=default_strats, format_func=lambda s: STRATEGY_LABELS.get(s, s))
        cmp_sub = cmp[cmp["strategy"].isin(strat)].copy()
        cmp_sub["Protocol & Tuning"] = cmp_sub["Protocol"] + np.where(cmp_sub["setting"] == "tuned", " · Tuned", "")
        fig_cmp = px.bar(cmp_sub, x="model", y="macro_f1", color="Protocol & Tuning", barmode="group",
                         labels={"model": "Model", "macro_f1": "Macro-F1"},
                         title="Macro-F1 Across Evaluation Protocols")
        st.plotly_chart(style_fig(fig_cmp, 380).update_yaxes(range=[max(0.5, float(cmp_sub["macro_f1"].min()) - 0.05), 1.01]), width="stretch")

        c_sel, c_imp = st.columns([1.0, 1.15], gap="large")
        with c_sel:
            scores = R["model_selection"]["scores"]
            sc_df = pd.DataFrame([{"Model": k, "Composite Score": v} for k, v in scores.items()]).sort_values("Composite Score", ascending=False)
            fig_sc = px.bar(sc_df, x="Model", y="Composite Score", color="Model", text_auto=".4f",
                            title="Tree Model Selection (40% DD + 40% Cross + 20% Mutated)")
            st.plotly_chart(style_fig(fig_sc, 320).update_layout(showlegend=False), width="stretch")
        with c_imp:
            gi = table("shap_global_importance.csv")
            if gi is not None:
                gi.columns = ["Feature", "Mean |SHAP|"]
                fig_gi = px.bar(gi.head(15).iloc[::-1], x="Mean |SHAP|", y="Feature", orientation="h",
                                title="Global Feature Importance (Top 15 SHAP)")
                st.plotly_chart(style_fig(fig_gi, 320), width="stretch")

        with st.expander("View detailed benchmark, feature selection & EDA tables"):
            disp_cmp = cmp_sub[["model", "setting", "Protocol", "accuracy", "precision", "recall", "macro_f1", "roc_auc", "pr_auc", "fpr", "pred_ms_per_1k"]].rename(columns={
                "model": "Model", "setting": "Setting", "accuracy": "Accuracy", "precision": "Precision",
                "recall": "Recall", "macro_f1": "Macro-F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                "fpr": "FPR", "pred_ms_per_1k": "Latency (ms/1k)",
            }).round(4)
            st.dataframe(disp_cmp, hide_index=True, width="stretch")
            fs_disp = pd.DataFrame(R["feature_selection"]["table"]).rename(columns={
                "subset": "Subset", "n_features": "Features", "fit_s": "Fit Time (s)",
                "pred_ms_per_1k": "Latency (ms/1k)", "dd_macro_f1": "Domain-Disjoint F1", "cross_macro_f1": "Cross-Dataset F1",
            }).round(4)
            st.dataframe(fs_disp, hide_index=True, width="stretch")
            image("shap_summary.png", caption="SHAP beeswarm summary across test samples")

    with r_tab2:
        rob = pd.DataFrame(R["robustness"])
        rob["Mutation"] = rob["mutation"].map(lambda x: MUTATION_LABELS.get(x, x))
        rob["Model"] = rob["model"]
        hm = rob.pivot(index="Model", columns="Mutation", values="delta_macro_f1")
        stab = pd.DataFrame(R["explanation_stability"])
        stab["Mutation"] = stab["mutation"].map(lambda x: MUTATION_LABELS.get(x, x))

        hcol, scol = st.columns([1.25, 1.0], gap="large")
        with hcol:
            fig_hm = px.imshow(hm, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=-0.65, zmax=0.05,
                               labels={"color": "Δ Macro-F1"}, title="Macro-F1 Change Under URL Mutation")
            st.plotly_chart(style_fig(fig_hm, 350), width="stretch")
        with scol:
            fig_st = px.bar(stab.sort_values("jaccard_top5"), x="jaccard_top5", y="Mutation", orientation="h",
                            labels={"jaccard_top5": "Top-5 SHAP Jaccard"}, title="SHAP Top-5 Jaccard Stability")
            st.plotly_chart(style_fig(fig_st, 350).update_xaxes(range=[0, 1]), width="stretch")

        u = R["final_model"]["uncertainty_test"]
        th = R["final_model"]["thresholds"]
        cc_col, sw_col = st.columns(2, gap="large")
        cal_curve = R["final_model"].get("calibration_curve")
        if cal_curve:
            cdf = pd.DataFrame(cal_curve)
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash", color="#64748b")))
            fig_cal.add_trace(go.Scatter(x=cdf["raw_pred"], y=cdf["raw_true"], mode="lines+markers", name=f"Raw (ECE={R['final_model']['ece_raw']:.4f})"))
            fig_cal.add_trace(go.Scatter(x=cdf["cal_pred"], y=cdf["cal_true"], mode="lines+markers", name=f"Isotonic (ECE={R['final_model']['ece_calibrated']:.4f})"))
            cc_col.plotly_chart(style_fig(fig_cal, 340).update_layout(title="Reliability Diagram", xaxis_title="Predicted probability", yaxis_title="Empirical rate"), width="stretch")

        sweep = R["final_model"].get("threshold_sweep")
        if sweep:
            sdf = pd.DataFrame(sweep)
            fig_sw = go.Figure()
            fig_sw.add_trace(go.Scatter(x=sdf["lo"], y=sdf["coverage"], mode="lines+markers", name="Coverage"))
            fig_sw.add_trace(go.Scatter(x=sdf["lo"], y=sdf["accuracy_decided"], mode="lines+markers", name="Decided Accuracy"))
            fig_sw.add_trace(go.Scatter(x=sdf["lo"], y=sdf["fpr_decided"], mode="lines+markers", name="Decided FPR"))
            fig_sw.add_trace(go.Scatter(x=sdf["lo"], y=sdf["fnr_decided"], mode="lines+markers", name="Decided FNR"))
            fig_sw.add_vline(x=th["legit_below"], line_dash="dash", line_color="#38bdf8",
                             annotation_text=f"Selected lo={th['legit_below']}", annotation_position="bottom right")
            sw_col.plotly_chart(style_fig(fig_sw, 340).update_layout(title="Lower Cutoff (lo) Trade-Off", xaxis_title="Lower cutoff (lo)"), width="stretch")

    with r_tab3:
        dr = R["drift"]
        ds_info = dr.get("distribution_shift_stream", {})
        d1, d2 = st.columns(2, gap="large")
        sw_tab = table("drift_shift_stream_windows.csv")
        if sw_tab is not None:
            sw_plot = sw_tab.rename(columns={"start": "Stream Index", "macro_f1": "Macro-F1", "accuracy": "Accuracy"})
            fig_ds = px.line(sw_plot, x="Stream Index", y=["Macro-F1", "Accuracy"], labels={"value": "Score"},
                             title="Distribution Shift Stream (LegitPhish → PhiUSIIL)")
            if ds_info.get("boundary_index"):
                fig_ds.add_vline(x=ds_info["boundary_index"], line_dash="dash", line_color="#b45309",
                                 annotation_text="Dataset boundary", annotation_position="bottom right")
            d1.plotly_chart(style_fig(fig_ds, 330).update_layout(legend_title_text=""), width="stretch")

        tmp_tab = table("drift_temporal.csv")
        if tmp_tab is not None:
            tmp_plot = tmp_tab.rename(columns={"chunk": "Chronological Chunk", "macro_f1": "Macro-F1", "recall_phishing": "Phishing Recall"})
            fig_tm = px.line(tmp_plot, x="Chronological Chunk", y=["Macro-F1", "Phishing Recall"], markers=True,
                             labels={"value": "Score"}, title="PhishTank Chronological Drift (Chunks 2–5)")
            d2.plotly_chart(style_fig(fig_tm, 330).update_layout(legend_title_text=""), width="stretch")

        with st.expander("Check your own chronological labelled CSV for drift (ADWIN)"):
            up_d = st.file_uploader("Upload CSV with `url` and `label` (1 = phishing, 0 = legitimate)", type="csv", key="drift")
            if up_d:
                df = pd.read_csv(up_d)
                cols = {c.lower(): c for c in df.columns}
                if "url" not in cols or "label" not in cols:
                    st.error("Need 'url' and 'label' columns.")
                else:
                    df = df.head(20000)
                    _, p_d = score(df[cols["url"]].astype(str).tolist())
                    y_d = df[cols["label"]].astype(int).values
                    err = ((p_d >= .5).astype(int) != y_d).astype(int)
                    w = max(50, len(err) // 10)
                    roll = pd.Series(1 - err).rolling(w).mean()
                    base_acc = R["final_model"]["test_calibrated"]["accuracy"]
                    recent = float(1 - err[-w:].mean())
                    from river import drift as rdrift
                    ad, alarms = rdrift.ADWIN(), []
                    for i, e in enumerate(err):
                        ad.update(float(e))
                        if ad.drift_detected:
                            alarms.append(i)
                    fig_r = px.line(roll, title=f"Rolling Accuracy (window={w})").add_hline(y=base_acc, line_dash="dash", annotation_text="Baseline")
                    st.plotly_chart(style_fig(fig_r, 300), width="stretch")
                    if recent < base_acc - 0.05 or alarms:
                        st.error(f"⚠️ Drift detected: recent accuracy {recent:.3f} vs. baseline {base_acc:.3f}; ADWIN alarms at {alarms[:5]}.")
                    else:
                        st.success(f"No significant drift detected (recent accuracy {recent:.3f} vs. baseline {base_acc:.3f}).")

        mc_path = ART / "model_card.md"
        if mc_path.exists():
            with st.expander("Model Card & Governance Documentation", expanded=False):
                st.markdown(mc_path.read_text(encoding="utf-8"))

st.markdown(
    "<div class='site-footer'>PhishGuard URL Intelligence · Automated URL risk scores are decision-support only and do not guarantee website safety · Open ⚙️ Settings for technical XAI &amp; research analytics</div>",
    unsafe_allow_html=True,
)
