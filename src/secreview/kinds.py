"""Canonical vulnerability-kind vocabulary, label aliases, and safe severity ceilings.

Two PARTIAL drivers from the FP8 eval are addressed here deterministically:

1. **Kind mislabeling** — the reviewer tags, e.g., a missing-rate-limit as
   `broken-authz`, which then makes its severity look inflated. A closed
   vocabulary + alias canonicalization collapses the label variants and gives
   the proofreader a fixed set to relabel into.

2. **Intrinsic severity inflation** for hardening classes — a missing security
   header rated `high`. For the handful of classes that have *no plausible*
   high-impact scenario, we apply a hard ceiling. Context-dependent classes
   (xss, sql-injection, broken-access-control, …) are deliberately NOT capped
   here — their severity is a judgment left to the proofreader's rubric, because
   a reflected XSS that steals an admin session really can be high.
"""

from __future__ import annotations

from .models import Severity

# Canonical kind -> one-line definition (the definition is fed to the proofreader
# so it relabels into a fixed, well-understood set).
CANONICAL_KINDS: dict[str, str] = {
    # injection / execution
    "sql-injection": "user input concatenated into a SQL query",
    "nosql-injection": "user input into a NoSQL query/operator ($where, etc.)",
    "command-injection": "user input reaches an OS shell/command",
    "code-injection": "user input reaches eval/exec/deserialization of code",
    "path-traversal": "user input controls a filesystem path (../ escapes)",
    "ssrf": "user input controls a server-side request target",
    "xxe": "XML parsed with external entities enabled on user input",
    "open-redirect": "user input controls a redirect destination",
    "prompt-injection": "user input reaches an LLM prompt/instruction context",
    "insecure-deserialization": "untrusted data deserialized unsafely (yaml/pickle)",
    # xss
    "xss": "user input rendered into HTML/JS without encoding (reflected/stored/DOM)",
    # access / auth
    "broken-access-control": "missing/incorrect authorization on a resource or action",
    "broken-authentication": "weak or bypassable authentication",
    "missing-authentication": "a sensitive endpoint has no authentication at all",
    "idor": "object reference not scoped to the requesting user",
    "csrf": "state-changing request without anti-CSRF protection",
    "session-management": "weak session id / fixation / missing session hardening",
    # crypto / secrets
    "hardcoded-secret": "credential/key/secret committed in source",
    "weak-cryptography": "broken/weak cipher or protocol for a security purpose",
    "weak-hash": "weak hash (md5/sha1) used where collision/preimage matters",
    "insecure-randomness": "non-CSPRNG used for a security-sensitive value",
    "sensitive-data-exposure": "sensitive data returned/logged/stored in the clear",
    # input handling
    "input-validation": "missing/insufficient validation of untrusted input",
    # hardening (bounded impact)
    "missing-security-header": "absent security header (CSP/HSTS/X-Frame-Options/…)",
    "missing-rate-limit": "no rate limiting on an abusable endpoint",
    "reverse-tabnabbing": "target=_blank without rel=noopener",
    "clickjacking": "framable sensitive page (no frame-busting/X-Frame-Options)",
    "missing-sri": "third-party script/style without subresource integrity",
    "verbose-error": "stack traces / internal detail leaked in errors",
    "information-disclosure": "low-sensitivity internal info disclosed",
    "dos": "unbounded resource consumption reachable by input",
    "code-quality": "non-security correctness/robustness defect",
}

# Common reviewer label variants -> canonical kind.
KIND_ALIASES: dict[str, str] = {
    "broken-authz": "broken-access-control",
    "broken-authorization": "broken-access-control",
    "authorization": "broken-access-control",
    "authz": "broken-access-control",
    "access-control": "broken-access-control",
    "missing-authorization": "broken-access-control",
    "broken-auth": "broken-authentication",
    "auth-bypass": "broken-authentication",
    "missing-input-validation": "input-validation",
    "improper-input-validation": "input-validation",
    "unrestricted-data-input": "input-validation",
    "weak-crypto": "weak-cryptography",
    "weak-encryption": "weak-cryptography",
    "weak-hashing": "weak-hash",
    "missing-csrf": "csrf",
    "missing-csrf-protection": "csrf",
    "csrf-vulnerability": "csrf",
    "cross-site-scripting": "xss",
    "reflected-xss": "xss",
    "stored-xss": "xss",
    "dom-xss": "xss",
    "rate-limiting": "missing-rate-limit",
    "no-rate-limit": "missing-rate-limit",
    "missing-rate-limiting": "missing-rate-limit",
    "security-header": "missing-security-header",
    "security-misconfiguration": "missing-security-header",
    "info-disclosure": "information-disclosure",
    "tabnabbing": "reverse-tabnabbing",
    "hardcoded-credentials": "hardcoded-secret",
    "hardcoded-credential": "hardcoded-secret",
    "secret-exposure": "hardcoded-secret",
    "sensitive-data": "sensitive-data-exposure",
    "ssjs-injection": "code-injection",
    "eval-injection": "code-injection",
    "deserialization": "insecure-deserialization",
    "unsafe-deserialization": "insecure-deserialization",
}

# HARD ceilings: classes with no plausible high-impact scenario. Anything not
# listed here keeps its (proofreader-calibrated) severity untouched.
HARD_SEVERITY_CEILING: dict[str, Severity] = {
    "missing-security-header": Severity.LOW,
    "reverse-tabnabbing": Severity.LOW,
    "clickjacking": Severity.LOW,
    "missing-sri": Severity.LOW,
    "verbose-error": Severity.LOW,
    "information-disclosure": Severity.LOW,
    "weak-hash": Severity.MEDIUM,
    "missing-rate-limit": Severity.MEDIUM,
    "code-quality": Severity.LOW,
}

_SEV_ORDER = [
    Severity.INFORMATIONAL, Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL,
]


def canonical_kind(kind: str) -> str:
    """Map a reviewer label to its canonical form. Unknown labels pass through
    unchanged (so we never silently drop a novel category)."""
    k = (kind or "").strip().lower()
    if k in CANONICAL_KINDS:
        return k
    return KIND_ALIASES.get(k, k)


def apply_severity_ceiling(kind: str, severity: Severity) -> Severity:
    """Cap severity for bounded-impact classes only. No-op for everything else."""
    ceil = HARD_SEVERITY_CEILING.get(canonical_kind(kind))
    if ceil is None:
        return severity
    if _SEV_ORDER.index(severity) > _SEV_ORDER.index(ceil):
        return ceil
    return severity
