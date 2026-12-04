"""Weak-supervision rule labeler and canonical attack-family normalizer.

Important evaluation invariant:
- Weak-supervision labels produced here are strictly for **training bootstrap** and
  **silver scale monitoring**. They are NEVER treated as ground truth for the
  manually reviewed Real-Traffic Gold Test Set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from log_ai.features import WindowFeatures
from log_ai.parser import ParsedAccessRecord
from log_ai.site_profile import SiteProfile

_HEX_ESCAPE_RE = re.compile(r"\\x[0-9a-fA-F]{2}")

# Path traversal & RCE signatures (matched against raw + URL-decoded text)
_TRAVERSAL_RE = re.compile(
    r"(?i)(?:\.\./|\.\.\\|%2e%2e|\.%2e|%2e\.|%252e|/etc/passwd|/etc/shadow|"
    r"/proc/self|/bin/sh|/bin/bash|win\.ini|boot\.ini)"
)
_RCE_EXPLOIT_RE = re.compile(
    r"(?i)(?:/cgi-bin/|nas_sharing\.cgi|php-cgi|phpunit/eval-stdin|thinkphp|"
    r"invokefunction|call_user_func|alfa_data|alfacgiapi|"
    r"wp_filemanager\.php|wp-plain\.php|wp-confiq\.php|"
    r"\b(?:c99|r57|shell|webshell|cmd)\.php|\(\)\s*\{|"
    r"(?:cmd|system)=[^&]*(?:wget|curl|chmod|/tmp|sh|bash|echo|base64))"
)

# SQLi / XSS / SSTI / JNDI signatures (checked in path, query, AND User-Agent)
_SQLI_RE = re.compile(
    r"(?i)(?:union[\s+/]*(?:/\*.*?\*/[\s+/]*)?(?:all[\s+/]+)?select\b|"
    r"['\"][\s+]*or[\s+]*['\"]?\d+['\"]?\s*=\s*['\"]?\d+|"
    r"\bor\s+1\s*=\s*1\b|\band\s+1\s*=\s*1\b|"
    r"(?:sleep|pg_sleep|benchmark|extractvalue|updatexml|load_file)\s*\(|"
    r"waitfor[\s+]+delay|information_schema|concat\s*\(\s*0x)"
)
_XSS_RE = re.compile(
    r"(?i)(?:<\s*/?\s*script\b|<\s*svg\b[^>]*(?:onload|onerror)|"
    r"\b(?:onload|onerror|onmouseover|onfocus)\s*=|javascript\s*:|"
    r"\b(?:alert|confirm|prompt)\s*\([^)]*\)|document\.cookie)"
)
_SSTI_RE = re.compile(
    r"(?i)(?:\{\{[^}]*(?:7\*7|__class__|__mro__|__subclasses__|config|self)[^}]*\}\}|"
    r"\$\{7\*7\}|#\{7\*7\}|freemarker\.template)"
)
_JNDI_RE = re.compile(r"(?i)\$\{(?:jndi|lower|upper|env|sys|ctx):")

# Open proxy / SSRF signatures
_SSRF_RE = re.compile(
    r"(?i)(?:169\.254\.169\.254|169\.254\.170\.2|metadata\.google\.internal|"
    r"\b(?:gopher|dict|file)://)"
)

# Secret / config / CMS / admin probe signatures
_SECRET_DOTFILE_RE = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\.[a-z0-9_-]+)?|%2eenv|\.git(?:/|$)|\.svn(?:/|$)|\.hg(?:/|$)|"
    r"\.htaccess|\.htpasswd|\.aws(?:/|$)|\.ssh(?:/|$)|\.ds_store|"
    r"appsettings\.json|config\.json|auth\.json|secrets?\.json|"
    r"composer\.json|package\.json|docker-compose\.ya?ml|id_rsa)"
)
_CMS_ADMIN_PROBE_RE = re.compile(
    r"(?i)(?:^/(?:wp-admin|wp-content|wp-includes|wp-login|wp-json|wordpress|"
    r"phpmyadmin|pma|admin|administrator|console|actuator|solr|manager/html|"
    r"sugar_version\.json|sdk/weblanguage|graphql|backup|backups|bak|old|"
    r"restore|back|xmlrpc\.php|server-status|server-info|telescope|debug|"
    r"vendor/phpunit)(?:/|$|\.)|"
    r"\.(?:php\d?|asp|aspx|jsp|do|cc|sql|bak|swp|orig)$)"
)

# Known internet-wide scanners & recon tools
_SCANNER_UA_RE = re.compile(
    r"(?i)(?:censysinspect|zgrab|infrawatch|masscan|nmap|nikto|nuclei|sqlmap|"
    r"gobuster|dirbuster|ffuf|wpscan|acunetix|nessus|qualys|openvas|"
    r"palo\s*alto|expanse|shodan|internetmeasurement|driftnet|l9explore|"
    r"l9tcpid|leakix|assetnote|libredtail-http|r00ts3c)"
)
_RECON_PATH_RE = re.compile(
    r"(?i)(?:^/(?:developmentserver|api/session|api/settings|identity|reconx-|"
    r"_next/|static/admin|public/home/js|security\.txt|webui|remote/login|"
    r"owa/|ecp/|autodiscover/|boaform/|HNAP1|geoserver|jenkins|hudson))"
)


@dataclass(frozen=True)
class LabelDecision:
    label: str
    family: str
    reason: str


def _safe_unquote(text: str) -> str:
    if "%" not in text:
        return text
    try:
        once = unquote(text)
        return unquote(once) if "%" in once else once
    except (ValueError, TypeError):
        return text


def _external_absolute_uri_host(raw_target: str, profile: SiteProfile) -> str | None:
    lowered = raw_target.lower()
    if not lowered.startswith(("http://", "https://")):
        return None
    try:
        parsed = urlsplit(raw_target)
    except ValueError:
        return "malformed_uri"
    if not parsed.netloc:
        return None
    if profile.is_self_domain(parsed.netloc):
        return None
    return parsed.netloc.lower()


def _detect_rce_family(combined: str) -> str | None:
    if "() {" in combined or "(){" in combined:
        return "rce:shellshock"
    if "nas_sharing.cgi" in combined.lower():
        return "rce:nas_cmd_injection"
    if "/cgi-bin/" in combined.lower():
        return "rce:cgi_exploit"
    if _TRAVERSAL_RE.search(combined):
        return "rce:path_traversal"
    if _RCE_EXPLOIT_RE.search(combined):
        return "rce:webshell_or_cmd"
    return None


def _detect_injection_family(combined: str) -> str | None:
    if _JNDI_RE.search(combined):
        return "injection:jndi_log4shell"
    if _SSTI_RE.search(combined):
        return "injection:ssti"
    if _SQLI_RE.search(combined):
        low = combined.lower()
        if "union" in low:
            return "injection:sqli_union"
        if any(k in low for k in ("sleep(", "pg_sleep(", "benchmark(", "waitfor")):
            return "injection:sqli_time_based"
        if any(k in low for k in ("extractvalue(", "updatexml(", "information_schema")):
            return "injection:sqli_error_schema"
        return "injection:sqli_boolean"
    if _XSS_RE.search(combined):
        low = combined.lower()
        if "<script" in low or "</script" in low:
            return "injection:xss_script"
        if "<svg" in low or "onload" in low or "onerror" in low:
            return "injection:xss_event_handler"
        return "injection:xss_js_uri"
    return None


def _detect_secret_cms_family(path: str) -> str | None:
    if path.startswith("/.well-known/"):
        return None
    low = path.lower()
    if _SECRET_DOTFILE_RE.search(low):
        if ".env" in low or "%2eenv" in low:
            return "probe:dotenv"
        if ".git" in low or ".svn" in low or ".hg" in low:
            return "probe:vcs_metadata"
        return "probe:config_secret"
    if _CMS_ADMIN_PROBE_RE.search(low):
        if low.startswith(("/wp-", "/wordpress")) or "xmlrpc.php" in low:
            return "probe:wordpress"
        if "phpmyadmin" in low or low.startswith("/pma"):
            return "probe:phpmyadmin"
        if any(low.endswith(ext) for ext in (".php", ".asp", ".aspx", ".jsp", ".do", ".cc")):
            return "probe:dynamic_script"
        if any(low.startswith(p) for p in ("/backup", "/bak", "/old", "/restore", "/back")):
            return "probe:backup_archive"
        return "probe:admin_panel"
    return None


_LOGIN_ENDPOINT_RE = re.compile(
    r"(?i)(?:clientlogin|/login(?:/|$)|/signin(?:/|$)|/auth(?:/|$)|/oauth(?:/|$)|/token(?:/|$))"
)


def _is_auth_compromise_target(record: ParsedAccessRecord, site: SiteProfile) -> bool:
    """Return True if a 200 response after an auth-error burst targets a login/WebDAV auth endpoint."""
    if _LOGIN_ENDPOINT_RE.search(record.path):
        return True
    return site.is_webdav_path(record.path) and record.method in (
        "PROPFIND",
        "PUT",
        "MKCOL",
        "MOVE",
        "DELETE",
        "OPTIONS",
    )


def weak_label_record(
    record: ParsedAccessRecord,
    window: WindowFeatures,
    *,
    profile: SiteProfile | None = None,
) -> LabelDecision:
    """Assign a weak-supervision (silver) label and canonical attack family."""
    site = profile or SiteProfile()

    # 1. Protocol abuse / binary probes / unparseable lines
    if (
        record.parse_error
        or record.is_malformed_request
        or record.method in ("<MALFORMED>", "<UNPARSEABLE>", "PRI")
        or _HEX_ESCAPE_RE.search(record.raw_request) is not None
    ):
        if record.method == "PRI":
            return LabelDecision("protocol_abuse", "proto:http2_preface", "http2_preface")
        if record.parse_error:
            return LabelDecision("protocol_abuse", "proto:unparseable", "unparseable_line")
        if r"\x03\x00" in record.raw_request:
            return LabelDecision("protocol_abuse", "proto:rdp_probe", "rdp_binary_probe")
        if r"\x16\x03" in record.raw_request:
            return LabelDecision("protocol_abuse", "proto:tls_on_http", "tls_clienthello")
        if "SSH-" in record.raw_request:
            return LabelDecision("protocol_abuse", "proto:ssh_banner", "ssh_banner")
        if "Gh0st" in record.raw_request:
            return LabelDecision("protocol_abuse", "proto:gh0st_rat", "gh0st_probe")
        return LabelDecision("protocol_abuse", "proto:malformed_binary", "malformed_request")

    decoded_path = _safe_unquote(record.path)
    decoded_query = _safe_unquote(record.query)
    decoded_ua = _safe_unquote(record.user_agent)
    combined_req = (
        f"{record.path} {decoded_path} {record.query} {decoded_query} "
        f"{record.user_agent} {decoded_ua}"
    )

    # 2. Path traversal / RCE
    rce_family = _detect_rce_family(combined_req)
    if rce_family is not None:
        return LabelDecision("path_traversal_rce", rce_family, "rce_or_traversal_signature")

    # 3. Injection (SQLi / XSS / SSTI / JNDI) — including in User-Agent
    inj_family = _detect_injection_family(combined_req)
    if inj_family is not None:
        return LabelDecision("injection_sqli_xss", inj_family, "injection_signature")

    # 4. Open proxy / SSRF
    if record.method == "CONNECT":
        return LabelDecision("open_proxy_ssrf", "proxy:connect_tunnel", "connect_method")
    ext_host = _external_absolute_uri_host(record.raw_target, site)
    if ext_host is not None:
        return LabelDecision("open_proxy_ssrf", "proxy:absolute_uri", f"external_uri:{ext_host}")
    if _SSRF_RE.search(combined_req):
        return LabelDecision("open_proxy_ssrf", "ssrf:metadata_or_scheme", "ssrf_signature")

    # 5. Auth brute-force abuse (burst-aware, ignoring isolated RSS 401s, /images/ 403s,
    # and normal non-login 200s from shared NAT IPs)
    is_non_benign_auth_err = record.status == 401 or (
        record.status == 403 and record.path not in site.benign_403_exact_paths
    )
    is_post_burst_compromise = record.status == 200 and _is_auth_compromise_target(record, site)
    if window.auth_err >= 5 and (is_non_benign_auth_err or is_post_burst_compromise):
        if site.is_webdav_path(record.path):
            return LabelDecision("auth_bruteforce_abuse", "auth:webdav_burst", "auth_err_burst")
        if site.is_rss_path(record.path):
            return LabelDecision("auth_bruteforce_abuse", "auth:rss_burst", "auth_err_burst")
        return LabelDecision("auth_bruteforce_abuse", "auth:login_burst", "auth_err_burst")

    # 6. Secret / CMS / admin probes (applies even when HTTP->HTTPS returns 301)
    is_known_app_path = site.is_rss_path(record.path) or site.is_webdav_path(record.path)
    if not is_known_app_path:
        secret_family = _detect_secret_cms_family(record.path)
        if secret_family is not None:
            return LabelDecision("secret_cms_probe", secret_family, "secret_or_cms_path")

    # 7. Recon scanners & unauthorized root method probes (405/413)
    if _SCANNER_UA_RE.search(record.user_agent):
        return LabelDecision("recon_scanner", "recon:known_scanner_ua", "scanner_ua")

    if record.status in (405, 413) and not site.is_method_allowed(record.method, record.path):
        return LabelDecision("recon_scanner", "recon:method_probe_405", f"status_{record.status}")

    if not is_known_app_path and not site.is_static_benign_path(record.path):
        if _RECON_PATH_RE.search(record.path):
            return LabelDecision("recon_scanner", "recon:known_probe_path", "recon_path")
        if record.status == 404 and window.err_rate >= 0.8 and window.uniq_paths >= 6:
            return LabelDecision("recon_scanner", "recon:dir_sweep_404", "high_404_sweep")

    # 8. Benign (static site, RSS API incl. benign 500/isolated 401, WebDAV, crawlers, mild 404)
    if site.is_rss_path(record.path):
        return LabelDecision("benign", "benign:rss_api", "rss_route")
    if site.is_webdav_path(record.path):
        return LabelDecision("benign", "benign:webdav", "webdav_route")
    if site.is_static_benign_path(record.path):
        return LabelDecision("benign", "benign:static_site", "static_route")
    return LabelDecision("benign", "benign:other_benign", "default_benign")


def normalize_template_key(record: ParsedAccessRecord, decision: LabelDecision) -> str:
    """Compute a normalized template key for capping training duplicates."""
    status_bucket = f"{record.status // 100}xx" if record.status > 0 else "0xx"
    first_seg = "/" + record.path.lstrip("/").split("/", 1)[0] if record.path else "/"
    return f"{decision.label}|{decision.family}|{record.method}|{first_seg[:32]}|{status_bucket}"
