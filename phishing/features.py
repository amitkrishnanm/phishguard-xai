"""URL normalization, offline feature extraction, reputation lookup and controlled URL mutations.

All features are computed offline from the URL string (plus an optional static Tranco Top-1M
domain-rank snapshot with multi-tenant hosting exclusions) with no live website access.
The scheme (http/https) and a leading "www." are removed before computing lexical and
host-derived features so models cannot learn dataset collection artefacts.
"""
import gzip
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import numpy as np
import pandas as pd

try:
    import tldextract
    _EXT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)  # offline snapshot
except Exception:  # pragma: no cover
    _EXT = None

SUSP_KW = [
    "login", "signin", "verify", "secure", "account", "update", "bank", "confirm",
    "password", "paypal", "webscr", "ebay", "free", "bonus", "support", "wallet",
    "billing", "suspend", "unlock", "invoice", "alert", "authenticate",
]
SUSP_TLD = {
    "zip", "mov", "xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "icu",
    "cyou", "buzz", "rest", "work", "monster", "cam", "sbs", "site", "live", "shop",
}
SUSP_EXT = (".exe", ".zip", ".apk", ".scr", ".bat", ".msi", ".rar", ".jar", ".dmg", ".sh", ".bin")
SPECIAL = set("@?&=_%~#$!*+,;:")
IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")
HEX_LONG_RE = re.compile(r"^[0-9a-fA-F]{12,}$")

TARGET_BRANDS = [
    "paypal", "amazon", "google", "apple", "microsoft", "netflix", "facebook",
    "instagram", "chase", "wellsfargo", "bankofamerica", "binance", "coinbase",
    "dhl", "fedex", "usps", "linkedin", "dropbox", "adobe", "yahoo", "outlook",
    "office365", "steam", "roblox", "metamask",
]
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rb.gy", "cutt.ly", "shorturl.at", "tiny.cc", "cli.gs", "su.pr",
}
MULTI_TENANT_HOSTS = {
    "godaddysites.com", "000webhostapp.com", "web.app", "firebaseapp.com",
    "herokuapp.com", "blogspot.com", "wordpress.com", "weebly.com", "wixsite.com",
    "github.io", "gitlab.io", "netlify.app", "vercel.app", "pages.dev",
    "duckdns.org", "ngrok.io", "ngrok-free.app", "amazonaws.com", "cloudfront.net",
    "azurewebsites.net", "workers.dev", "googleusercontent.com", "googleapis.com",
    "myshopify.com", "squarespace.com", "cprapid.com", "xsph.ru", "ucoz.ru",
}
_LEET_TRANS = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})

FEATURE_NAMES = [
    "url_length", "hostname_length", "domain_name_length", "tld_length", "path_length",
    "query_length", "num_digits", "digit_ratio", "num_dots", "num_hyphens", "num_underscores",
    "num_special_chars", "num_slashes", "path_depth", "query_param_count", "num_subdomains",
    "domain_depth", "has_ip", "has_at_sign", "has_port", "double_slash_in_path",
    "num_pct_encoded", "url_entropy", "domain_entropy", "susp_keyword_count",
    "susp_keyword_in_host", "has_hyphen_in_domain", "domain_digit_count", "susp_tld",
    "susp_file_extension", "num_tokens", "longest_token_len",
    # Cybersecurity & offline domain-reputation features
    "brand_in_subdomain", "brand_mismatch", "typosquat_hit", "has_punycode",
    "is_shortener", "is_cloud_or_free_host", "path_entropy", "query_entropy",
    "long_random_token", "tranco_score",
]

_ROOT_DIR = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- offline Tranco snapshot
@lru_cache(maxsize=1)
def _load_tranco_ranks() -> dict:
    """Load offline Tranco Top-1M domain -> 1-based rank dictionary if available."""
    candidates = [
        _ROOT_DIR / "artifacts" / "tranco_top1m.txt.gz",
        _ROOT_DIR / "data" / "tranco_top1m.csv",
    ]
    ranks = {}
    for p in candidates:
        if not p.exists():
            continue
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
                for idx, line in enumerate(f, start=1):
                    dom = line.strip().lower()
                    if dom:
                        ranks[dom] = idx
        else:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split(",", 1)
                    if len(parts) == 2 and parts[0].isdigit():
                        ranks[parts[1].lower()] = int(parts[0])
        if ranks:
            break
    return ranks


def get_tranco_rank(domain: str):
    """Return 1-based Tranco rank for a registered domain, or None if unranked."""
    if not domain:
        return None
    return _load_tranco_ranks().get(domain.lower())


def export_tranco_gz(out_path) -> bool:
    """Write a compact gzipped domain list from loaded Tranco ranks for deployment without data/."""
    ranks = _load_tranco_ranks()
    if not ranks:
        return False
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(ranks.items(), key=lambda kv: kv[1])
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for dom, _ in ordered:
            f.write(dom + "\n")
    return True


# --------------------------------------------------------------------------- helpers
def normalize_url(url) -> str:
    u = str(url).strip().strip("\"'")
    if not u:
        return ""
    if "://" not in u:
        u = "http://" + u
    try:
        s = urlsplit(u)
        netloc = s.netloc.lower()
        return urlunsplit((s.scheme.lower(), netloc, s.path, s.query, s.fragment))
    except ValueError:
        return u


def _core(n: str) -> str:
    c = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", n)
    return re.sub(r"^www\.", "", c)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _host(n: str) -> str:
    try:
        return (urlsplit(n).hostname or "").lower()
    except ValueError:
        return ""


def _edit_dist_le1(a: str, b: str) -> bool:
    """Fast check whether Levenshtein/Damerau-1 distance between a and b is exactly 1."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    la, lb = len(a), len(b)
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            return a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]
        return False
    if la > lb:
        a, b = b, a
    i = j = mismatches = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            mismatches += 1
            if mismatches > 1:
                return False
            j += 1
        else:
            i += 1
            j += 1
    return True


def registered_domain(url) -> str:
    """Registered domain (e.g. 'login.example.co.uk' -> 'example.co.uk'); IPs stay as-is."""
    host = _host(normalize_url(url))
    if not host or IP_RE.match(host) or host.count(":") >= 2:
        return host
    if _EXT is not None:
        ext = _EXT(host)
        top_dom = getattr(ext, "top_domain_under_public_suffix", None)
        if top_dom:
            return top_dom
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def _parse_components(url: str) -> dict:
    n = normalize_url(url)
    try:
        s = urlsplit(n)
        raw_host = (s.hostname or "").lower()
        path, query, fragment = s.path or "", s.query or "", s.fragment or ""
        try:
            has_port = int(s.port is not None)
            port = s.port
        except ValueError:
            has_port = 1
            port = None
    except ValueError:
        raw_host, path, query, fragment, has_port, port = "", "", "", "", 0, None

    is_ip = bool(IP_RE.match(raw_host)) or raw_host.count(":") >= 2
    host = raw_host
    if not is_ip and host.startswith("www.") and host.count(".") >= 2:
        # Match _core() so host-derived features cannot learn dataset "www." collection bias
        host = host[4:]

    if _EXT is not None and host and not is_ip:
        ext = _EXT(host)
        sub = [x for x in ext.subdomain.split(".") if x and x != "www"]
        domain, suffix = ext.domain, ext.suffix
        reg_dom = getattr(ext, "top_domain_under_public_suffix", None) or host
    else:
        labels = host.split(".")
        sub = [x for x in labels[:-2] if x and x != "www"] if not is_ip else []
        domain = labels[-2] if len(labels) >= 2 and not is_ip else host
        suffix = labels[-1] if len(labels) >= 2 and not is_ip else ""
        reg_dom = f"{domain}.{suffix}" if suffix else host

    return dict(
        normalized=n, core=_core(n), raw_host=raw_host, host=host, is_ip=is_ip,
        sub=sub, domain=domain, suffix=suffix, reg_dom=reg_dom,
        path=path, query=query, fragment=fragment, has_port=has_port, port=port,
    )


# --------------------------------------------------------------------------- features
def extract_features(url) -> dict:
    c = _parse_components(url)
    n, core, host, is_ip = c["normalized"], c["core"], c["host"], c["is_ip"]
    sub, domain, suffix, reg_dom = c["sub"], c["domain"], c["suffix"], c["reg_dom"]
    path, query, has_port = c["path"], c["query"], c["has_port"]

    L = max(len(core), 1)
    digits = sum(ch.isdigit() for ch in core)
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", core) if t]
    low = core.lower()
    tld_last = suffix.split(".")[-1] if suffix else ""
    path_segments = [p for p in path.split("/") if p]

    # Brand impersonation & typosquatting
    sub_str = ".".join(sub).lower()
    sub_norm = sub_str.translate(_LEET_TRANS)
    dom_low = domain.lower()
    dom_norm = dom_low.translate(_LEET_TRANS)
    pq_norm = (path + "?" + query).lower().translate(_LEET_TRANS)

    brand_in_sub = int(any(b in sub_str or b in sub_norm for b in TARGET_BRANDS)) if sub_str else 0
    brand_mismatch = 0
    if not is_ip:
        for b in TARGET_BRANDS:
            if dom_low != b and (b in sub_norm or b in dom_norm or b in pq_norm):
                brand_mismatch = 1
                break

    typosquat = 0
    if not is_ip and 4 <= len(dom_low) <= 20:
        for b in TARGET_BRANDS:
            if len(b) >= 5 and dom_low != b:
                if dom_norm == b or _edit_dist_le1(dom_low, b) or _edit_dist_le1(dom_norm, b):
                    typosquat = 1
                    break

    is_short = int(reg_dom in SHORTENER_DOMAINS)
    is_cloud = int(reg_dom in MULTI_TENANT_HOSTS or host in MULTI_TENANT_HOSTS)
    pq_tokens = [t for t in re.split(r"[^A-Za-z0-9]+", path + " " + query) if t]
    long_rand = max(
        (len(t) for t in pq_tokens if len(t) >= 12 and (HEX_LONG_RE.match(t) or (_entropy(t) >= 3.4 and sum(ch.isdigit() for ch in t) >= 2))),
        default=0,
    )

    tranco_score = 0.0
    if not is_ip and not is_short and not is_cloud:
        rk = get_tranco_rank(reg_dom)
        if rk is not None and rk >= 1:
            tranco_score = max(0.0, (7.0 - math.log10(rk)) / 7.0)

    return {
        "url_length": len(core),
        "hostname_length": len(host),
        "domain_name_length": len(domain),
        "tld_length": len(suffix),
        "path_length": len(path),
        "query_length": len(query),
        "num_digits": digits,
        "digit_ratio": digits / L,
        "num_dots": core.count("."),
        "num_hyphens": core.count("-"),
        "num_underscores": core.count("_"),
        "num_special_chars": sum(ch in SPECIAL for ch in core),
        "num_slashes": path.count("/"),
        "path_depth": len(path_segments),
        "query_param_count": len(parse_qsl(query, keep_blank_values=True)) if query else 0,
        "num_subdomains": len(sub),
        "domain_depth": len([x for x in host.split(".") if x]),
        "has_ip": int(is_ip),
        "has_at_sign": int("@" in n),
        "has_port": has_port,
        "double_slash_in_path": int("//" in path),
        "num_pct_encoded": len(re.findall(r"%[0-9a-fA-F]{2}", n)),
        "url_entropy": _entropy(core),
        "domain_entropy": _entropy(host),
        "susp_keyword_count": sum(low.count(k) for k in SUSP_KW),
        "susp_keyword_in_host": int(any(k in host for k in SUSP_KW)),
        "has_hyphen_in_domain": int("-" in domain),
        "domain_digit_count": sum(ch.isdigit() for ch in host),
        "susp_tld": int(tld_last in SUSP_TLD),
        "susp_file_extension": int(path.lower().endswith(SUSP_EXT)),
        "num_tokens": len(tokens),
        "longest_token_len": max((len(t) for t in tokens), default=0),
        "brand_in_subdomain": brand_in_sub,
        "brand_mismatch": brand_mismatch,
        "typosquat_hit": typosquat,
        "has_punycode": int("xn--" in host),
        "is_shortener": is_short,
        "is_cloud_or_free_host": is_cloud,
        "path_entropy": _entropy(path),
        "query_entropy": _entropy(query),
        "long_random_token": long_rand,
        "tranco_score": tranco_score,
    }


def featurize(urls, verbose=False) -> pd.DataFrame:
    urls = list(urls)
    rows = []
    for i, u in enumerate(urls):
        rows.append(extract_features(u))
        if verbose and (i + 1) % 20000 == 0:
            print(f"    featurized {i + 1:,}/{len(urls):,}")
    return pd.DataFrame(rows, columns=FEATURE_NAMES).astype(float)


def analyze_url_anatomy(url) -> dict:
    """Structured URL anatomy & cybersecurity inspection breakdown for the UI."""
    c = _parse_components(url)
    f = extract_features(url)
    rk = None if c["is_ip"] else get_tranco_rank(c["reg_dom"])
    return {
        "normalized_url": c["normalized"],
        "registered_domain": c["reg_dom"],
        "subdomain": ".".join(c["sub"]) or "(none)",
        "domain_label": c["domain"],
        "tld": c["suffix"] or "(none)",
        "path": c["path"] or "/",
        "query": c["query"] or "(none)",
        "port": c["port"],
        "tranco_rank": rk,
        "is_multi_tenant": bool(f["is_cloud_or_free_host"]),
        "is_shortener": bool(f["is_shortener"]),
        "brand_mismatch": bool(f["brand_mismatch"]),
        "typosquat_hit": bool(f["typosquat_hit"]),
        "has_punycode": bool(f["has_punycode"]),
    }


def suspicious_characteristics(url) -> list:
    """Human-readable red flags used by the Streamlit app."""
    f = extract_features(url)
    flags = []
    if f["has_ip"]: flags.append("Host is a raw IP address")
    if f["has_at_sign"]: flags.append("Contains '@' (can hide the real destination)")
    if f["has_punycode"]: flags.append("Contains punycode ('xn--' IDN homograph risk)")
    if f["typosquat_hit"]: flags.append("Registered domain resembles a targeted brand (typosquatting)")
    if f["brand_in_subdomain"]: flags.append("Brand keyword appears in subdomain rather than registered domain")
    if f["brand_mismatch"]: flags.append("Targeted brand name appears in URL outside its official domain")
    if f["is_cloud_or_free_host"]: flags.append("Hosted on a multi-tenant/free hosting platform often abused for phishing")
    if f["is_shortener"]: flags.append("Uses a URL shortener (hides true destination)")
    if f["num_subdomains"] >= 3: flags.append(f"Many subdomains ({int(f['num_subdomains'])})")
    if f["url_length"] > 75: flags.append(f"Long URL ({int(f['url_length'])} characters)")
    if f["susp_keyword_count"] >= 2: flags.append(f"Several sensitive keywords ({int(f['susp_keyword_count'])})")
    if f["has_hyphen_in_domain"]: flags.append("Hyphen in the domain name")
    if f["susp_tld"]: flags.append("Top-level domain often abused for phishing")
    if f["susp_file_extension"]: flags.append("Points to an executable/archive file")
    if f["has_port"]: flags.append("Non-standard port in the URL")
    if f["num_pct_encoded"] >= 3: flags.append("Heavy percent-encoding")
    if f["digit_ratio"] > 0.25: flags.append("High share of digits")
    if f["url_entropy"] > 4.6: flags.append("High character randomness (entropy)")
    if f["long_random_token"] >= 16: flags.append(f"Long obfuscated/random token ({int(f['long_random_token'])} chars)")
    if f["double_slash_in_path"]: flags.append("Double slash inside the path (redirect trick)")
    return flags


# --------------------------------------------------------------------------- mutations
# Every mutation only touches components that do not change which site the URL
# *is* in the dataset (the label is kept). They are applied to offline strings.
_SEGMENTS = ["index", "home", "en", "v2", "content", "page", "view", "main"]
_PREFIXES = ["cdn", "static", "m", "app", "portal", "img", "assets"]
_LEET = {"o": "0", "l": "1", "e": "3", "a": "4", "s": "5"}


def _rand_token(rng, k=8):
    return "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), size=k))


def mutate_url(url, kind: str, rng: np.random.Generator) -> str:
    n = normalize_url(url)
    try:
        s = urlsplit(n)
    except ValueError:
        return n
    scheme, netloc, path, query, frag = s.scheme, s.netloc, s.path, s.query, s.fragment
    host = (s.hostname or "")
    if kind == "subdomain_insertion":
        if netloc and not IP_RE.match(host) and "@" not in netloc:
            netloc = f"{rng.choice(_PREFIXES)}{rng.integers(1, 99)}.{netloc}"
    elif kind == "path_modification":
        path = path.rstrip("/") + "/" + str(rng.choice(_SEGMENTS))
    elif kind == "query_param_modification":
        extra = f"ref={_rand_token(rng, 6)}&utm_source={_rand_token(rng, 5)}"
        query = f"{query}&{extra}" if query else extra
    elif kind == "url_encoding":
        if not path or path == "/":
            path = "/" + str(rng.choice(_SEGMENTS))
        chars = list(path)
        idx = [i for i, ch in enumerate(chars) if ch.isalnum()]
        for i in rng.permutation(idx)[:3]:
            chars[i] = f"%{ord(chars[i]):02X}"
        path = "".join(chars)
    elif kind == "char_substitution":
        text = list(path + ("?" + query if query else ""))
        idx = [i for i, ch in enumerate(text) if ch.lower() in _LEET]
        if idx:
            for i in rng.permutation(idx)[:3]:
                text[i] = _LEET[text[i].lower()]
            joined = "".join(text)
            path, _, query = joined.partition("?")
        else:
            path = path.rstrip("/") + "/l1nk"
    elif kind == "irrelevant_components":
        path = path.rstrip("/") + f";jsessionid={_rand_token(rng, 12)}"
        frag = frag or "top"
    else:
        raise ValueError(kind)
    return urlunsplit((scheme, netloc, path, query, frag))


MUTATIONS = [
    "subdomain_insertion", "path_modification", "query_param_modification",
    "url_encoding", "char_substitution", "irrelevant_components",
]
