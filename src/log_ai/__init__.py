"""Lightweight INT8 ONNX small language model for Nginx attack detection."""

__version__ = "0.1.0"

ATTACK_CLASSES: tuple[str, ...] = (
    "benign",
    "recon_scanner",
    "secret_cms_probe",
    "protocol_abuse",
    "open_proxy_ssrf",
    "path_traversal_rce",
    "injection_sqli_xss",
    "auth_bruteforce_abuse",
)

IMMEDIATE_ALERT_CLASSES: frozenset[str] = frozenset(
    {
        "path_traversal_rce",
        "injection_sqli_xss",
        "auth_bruteforce_abuse",
    }
)
