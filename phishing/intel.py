"""Optional live host inspection (DNS resolution + TLS certificate check) for the Streamlit UI.

Never used by the offline ML pipeline so benchmarks remain 100% reproducible.
Only performs lightweight socket/TLS handshakes with short timeouts; never downloads or executes page content.
"""
import datetime as _dt
import socket
import ssl
from urllib.parse import urlsplit

from .features import IP_RE, normalize_url


def _format_dn(tuples) -> str:
    parts = []
    for item in tuples or ():
        for k, v in item:
            if k in ("commonName", "organizationName"):
                parts.append(f"{k}={v}")
    return ", ".join(parts) if parts else "(unavailable)"


def inspect_live_host(url: str, timeout: float = 3.0) -> dict:
    """Safely check DNS resolution and TLS certificate metadata for a URL's host."""
    n = normalize_url(url)
    host = (urlsplit(n).hostname or "").lower()
    out = {
        "host": host,
        "dns_resolved": False,
        "ip_addresses": [],
        "tls_available": False,
        "tls_issuer": None,
        "tls_subject": None,
        "tls_valid_from": None,
        "tls_valid_until": None,
        "tls_days_remaining": None,
        "error": None,
    }
    if not host:
        out["error"] = "No valid hostname in URL"
        return out

    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        ips = sorted({info[4][0] for info in infos})
        out["dns_resolved"] = bool(ips)
        out["ip_addresses"] = ips[:6]
    except Exception as e:
        out["error"] = f"DNS lookup failed: {e}"
        return out

    if IP_RE.match(host):
        out["error"] = "Raw IP host (skipping hostname TLS verification)"
        return out

    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, 443), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
                out["tls_available"] = True
                out["tls_issuer"] = _format_dn(cert.get("issuer"))
                out["tls_subject"] = _format_dn(cert.get("subject"))
                nb = cert.get("notBefore")
                na = cert.get("notAfter")
                out["tls_valid_from"] = nb
                out["tls_valid_until"] = na
                if na:
                    exp = _dt.datetime.strptime(na, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=_dt.timezone.utc)
                    now = _dt.datetime.now(_dt.timezone.utc)
                    out["tls_days_remaining"] = int((exp - now).days)
    except Exception as e:
        out["error"] = f"TLS check failed on port 443: {e}"
    return out
