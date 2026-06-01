"""CWE classification: a curated working set of weaknesses grouped by their
CWE-699 (Software Development view) family, with severity ceilings and a
deterministic label->CWE resolver.

Design (see the taxonomy discussion):
  - The agent classifies coarse-to-fine: pick a FAMILY (one of ~14 CWE-699
    categories), then a specific CWE within it. Picking from ~14 then a handful
    is far more reliable for a local model than choosing among 940 CWEs.
  - A finding that doesn't fit any specific CWE may use the FAMILY id itself as a
    graceful coarse fallback, and anything truly out of scope resolves to
    CWE-NONE — never shoehorned into a wrong specific CWE.
  - Severity ceilings hang off the CWE for bounded-impact classes only;
    context-dependent classes (injection, XSS, authz) carry no cap and are left
    to the proofreader's judgement.
"""

from __future__ import annotations

from .models import Severity

# CWE-699 categories we roll up into (family id -> human name).
FAMILIES: dict[str, str] = {
    "CWE-137": "Data Neutralization Issues",
    "CWE-1215": "Data Validation Issues",
    "CWE-1212": "Authorization Errors",
    "CWE-1211": "Authentication Errors",
    "CWE-1217": "User Session Errors",
    "CWE-1216": "Lockout Mechanism Errors",
    "CWE-1219": "File Handling Issues",
    "CWE-1213": "Random Number Issues",
    "CWE-1210": "Audit / Logging Errors",
    "CWE-399": "Resource Management Errors",
    "CWE-310": "Cryptographic Issues",
    "CWE-442": "Web Problems",
    "CWE-199": "Information Management Errors",
    "CWE-1006": "Bad Coding Practices",
}

# Specific weakness catalog: cwe id -> (name, family id, severity ceiling or None).
# Ceiling = the highest severity this class can plausibly justify; None = no cap.
CWE_CATALOG: dict[str, tuple[str, str, Severity | None]] = {
    # --- Data Neutralization (injection / output encoding) -------------------
    "CWE-79": ("Cross-site Scripting", "CWE-137", None),
    "CWE-89": ("SQL Injection", "CWE-137", None),
    "CWE-78": ("OS Command Injection", "CWE-137", None),
    "CWE-94": ("Code Injection", "CWE-137", None),
    "CWE-90": ("LDAP Injection", "CWE-137", None),
    "CWE-1336": ("Server-Side Template Injection", "CWE-137", None),
    "CWE-943": ("NoSQL / Data-Query Injection", "CWE-137", None),
    "CWE-918": ("Server-Side Request Forgery", "CWE-137", None),
    "CWE-1427": ("LLM Prompt Injection", "CWE-137", None),
    "CWE-113": ("HTTP Response Splitting", "CWE-137", Severity.MEDIUM),
    "CWE-117": ("Log Injection", "CWE-137", Severity.LOW),
    # --- Data Validation -----------------------------------------------------
    "CWE-20": ("Improper Input Validation", "CWE-1215", None),
    "CWE-915": ("Mass Assignment", "CWE-1215", None),
    "CWE-502": ("Insecure Deserialization", "CWE-1215", None),
    "CWE-611": ("XML External Entity (XXE)", "CWE-1215", None),
    "CWE-1321": ("Prototype Pollution", "CWE-1215", None),
    "CWE-345": ("Insufficient Verification of Data Authenticity", "CWE-1215", None),
    "CWE-697": ("Incorrect Comparison (type juggling)", "CWE-1215", Severity.MEDIUM),
    # --- Authorization -------------------------------------------------------
    "CWE-862": ("Missing Authorization", "CWE-1212", None),
    "CWE-863": ("Incorrect Authorization", "CWE-1212", None),
    "CWE-639": ("Insecure Direct Object Reference", "CWE-1212", None),
    "CWE-285": ("Improper Authorization", "CWE-1212", None),
    "CWE-732": ("Incorrect Permission Assignment", "CWE-1212", None),
    # --- Authentication ------------------------------------------------------
    "CWE-287": ("Improper Authentication", "CWE-1211", None),
    "CWE-306": ("Missing Authentication for Critical Function", "CWE-1211", None),
    "CWE-798": ("Use of Hard-coded Credentials", "CWE-1211", None),
    "CWE-204": ("Observable Response Discrepancy (user enumeration)", "CWE-1211", Severity.LOW),
    "CWE-521": ("Weak Password Requirements", "CWE-1211", Severity.MEDIUM),
    "CWE-640": ("Weak Password Recovery", "CWE-1211", Severity.MEDIUM),
    # --- User Session --------------------------------------------------------
    "CWE-384": ("Session Fixation", "CWE-1217", Severity.MEDIUM),
    "CWE-613": ("Insufficient Session Expiration", "CWE-1217", Severity.MEDIUM),
    "CWE-1004": ("Sensitive Cookie Without HttpOnly", "CWE-1217", Severity.LOW),
    "CWE-614": ("Sensitive Cookie Without Secure Flag", "CWE-1217", Severity.LOW),
    # --- Lockout / abuse -----------------------------------------------------
    "CWE-799": ("Improper Control of Interaction Frequency (rate limit)", "CWE-1216", Severity.MEDIUM),
    "CWE-307": ("Improper Restriction of Excessive Authentication Attempts", "CWE-1216", Severity.MEDIUM),
    # --- File Handling -------------------------------------------------------
    "CWE-22": ("Path Traversal", "CWE-1219", None),
    "CWE-98": ("PHP Remote/Local File Inclusion", "CWE-1219", None),
    "CWE-434": ("Unrestricted File Upload", "CWE-1219", None),
    "CWE-73": ("External Control of File Name or Path", "CWE-1219", None),
    # --- Randomness ----------------------------------------------------------
    "CWE-330": ("Use of Insufficiently Random Values", "CWE-1213", Severity.MEDIUM),
    "CWE-338": ("Use of Cryptographically Weak PRNG", "CWE-1213", Severity.MEDIUM),
    # --- Audit / Logging -----------------------------------------------------
    "CWE-778": ("Insufficient Logging", "CWE-1210", Severity.LOW),
    "CWE-532": ("Insertion of Sensitive Information into Log", "CWE-1210", Severity.LOW),
    # --- Resource Management -------------------------------------------------
    "CWE-400": ("Uncontrolled Resource Consumption (DoS)", "CWE-399", Severity.MEDIUM),
    "CWE-362": ("Race Condition", "CWE-399", None),
    "CWE-401": ("Memory / Resource Leak", "CWE-399", Severity.LOW),
    # --- Cryptography --------------------------------------------------------
    "CWE-327": ("Broken or Risky Cryptographic Algorithm", "CWE-310", None),
    "CWE-328": ("Use of Weak Hash", "CWE-310", Severity.MEDIUM),
    "CWE-326": ("Inadequate Encryption Strength", "CWE-310", Severity.MEDIUM),
    "CWE-916": ("Password Hash With Insufficient Computational Effort", "CWE-310", Severity.MEDIUM),
    "CWE-319": ("Cleartext Transmission of Sensitive Information", "CWE-310", Severity.MEDIUM),
    "CWE-208": ("Observable Timing Discrepancy", "CWE-310", Severity.MEDIUM),
    # --- Web Problems --------------------------------------------------------
    "CWE-352": ("Cross-Site Request Forgery", "CWE-442", Severity.MEDIUM),
    "CWE-601": ("Open Redirect", "CWE-442", Severity.MEDIUM),
    "CWE-1021": ("Improper Restriction of Rendered UI Layers (Clickjacking)", "CWE-442", Severity.LOW),
    "CWE-1022": ("Reverse Tabnabbing", "CWE-442", Severity.LOW),
    "CWE-942": ("Permissive Cross-domain Policy (CORS)", "CWE-442", Severity.MEDIUM),
    "CWE-693": ("Protection Mechanism Failure (missing security header)", "CWE-442", Severity.LOW),
    # --- Information Management ----------------------------------------------
    "CWE-200": ("Exposure of Sensitive Information", "CWE-199", Severity.LOW),
    "CWE-209": ("Generation of Error Message Containing Sensitive Information", "CWE-199", Severity.LOW),
    "CWE-312": ("Cleartext Storage of Sensitive Information", "CWE-199", Severity.MEDIUM),
    # --- Bad Coding Practices ------------------------------------------------
    "CWE-710": ("Improper Adherence to Coding Standards", "CWE-1006", Severity.LOW),
    "CWE-561": ("Dead Code", "CWE-1006", Severity.LOW),
    "CWE-476": ("NULL Pointer Dereference", "CWE-1006", Severity.LOW),
    "CWE-252": ("Unchecked Return Value", "CWE-1006", Severity.LOW),
    "CWE-457": ("Use of Uninitialized Variable", "CWE-1006", Severity.LOW),
}

# Sentinel for genuinely non-security / out-of-scope findings. Never force-fit.
NONE_CWE = "CWE-NONE"

# Common free-form reviewer labels -> CWE id. Keys are lowercase kebab-case.
LABEL_TO_CWE: dict[str, str] = {
    # injection / xss
    "xss": "CWE-79", "cross-site-scripting": "CWE-79", "reflected-xss": "CWE-79",
    "stored-xss": "CWE-79", "dom-xss": "CWE-79", "csp-injection": "CWE-79",
    "sql-injection": "CWE-89", "sqli": "CWE-89",
    "command-injection": "CWE-78", "os-command-injection": "CWE-78",
    "code-injection": "CWE-94", "eval-injection": "CWE-94", "ssjs": "CWE-94",
    "ssjs-injection": "CWE-94", "injection": "CWE-94",
    "ssti": "CWE-1336", "server-side-template-injection": "CWE-1336",
    "nosql-injection": "CWE-943",
    "ldap-injection": "CWE-90",
    "ssrf": "CWE-918",
    "prompt-injection": "CWE-1427",
    "http-response-splitting": "CWE-113", "response-splitting": "CWE-113",
    "log-injection": "CWE-117",
    # validation
    "input-validation": "CWE-20", "missing-input-validation": "CWE-20",
    "improper-input-validation": "CWE-20", "missing-validation": "CWE-20",
    "insufficient-input-validation": "CWE-20", "insecure-validation": "CWE-20",
    "input-validation-bypass": "CWE-20", "validation": "CWE-20",
    "unrestricted-data-input": "CWE-20",
    "mass-assignment": "CWE-915",
    "insecure-deserialization": "CWE-502", "deserialization": "CWE-502",
    "unsafe-deserialization": "CWE-502",
    "xxe": "CWE-611",
    "prototype-pollution": "CWE-1321",
    "type-juggling": "CWE-697", "type-safety": "CWE-697",
    "data-integrity": "CWE-345", "integrity-bypass": "CWE-345", "tampering": "CWE-345",
    # authz
    "broken-authz": "CWE-862", "broken-access-control": "CWE-862",
    "broken-authorization": "CWE-862", "authz": "CWE-862",
    "access-control": "CWE-862", "missing-authorization": "CWE-862",
    "authorization-bypass": "CWE-862", "authorization": "CWE-862",
    "idor": "CWE-639", "insecure-direct-object-reference": "CWE-639",
    # authn
    "broken-authentication": "CWE-287", "broken-auth": "CWE-287",
    "auth-bypass": "CWE-287", "authentication-bypass": "CWE-287",
    "missing-authentication": "CWE-306",
    "hardcoded-secret": "CWE-798", "hardcoded-credential": "CWE-798",
    "hardcoded-credentials": "CWE-798", "secret-exposure": "CWE-798",
    "weak-credential": "CWE-798", "backdoor": "CWE-798",
    "user-enumeration": "CWE-204",
    "weak-password-policy": "CWE-521", "weak-password": "CWE-521",
    # session
    "session-fixation": "CWE-384", "session-management": "CWE-384",
    "weak-session-id": "CWE-384", "weak-session": "CWE-384",
    "missing-httponly-cookie": "CWE-1004", "insecure-cookie": "CWE-1004",
    "cookie-security": "CWE-1004",
    # lockout
    "missing-rate-limit": "CWE-799", "rate-limiting": "CWE-799",
    "no-rate-limit": "CWE-799", "missing-rate-limiting": "CWE-799",
    "weak-rate-limiting": "CWE-799", "rate-limit-bypass": "CWE-799",
    # files
    "path-traversal": "CWE-22", "directory-traversal": "CWE-22",
    "file-inclusion": "CWE-98", "local-file-inclusion": "CWE-98",
    "unrestricted-file-upload": "CWE-434", "file-upload": "CWE-434",
    "arbitrary-file-write": "CWE-434",
    "directory-listing": "CWE-200",
    # randomness
    "insecure-randomness": "CWE-330", "predictable-identifier": "CWE-330",
    "weak-prng": "CWE-338",
    # logging
    "missing-audit-logging": "CWE-778", "missing-logging": "CWE-778",
    "insufficient-logging-monitoring": "CWE-778", "missing-audit": "CWE-778",
    # resource
    "denial-of-service": "CWE-400", "dos": "CWE-400",
    "resource-exhaustion": "CWE-400",
    "race-condition": "CWE-362",
    "memory-leak": "CWE-401", "resource-leak": "CWE-401",
    # crypto
    "weak-cryptography": "CWE-327", "weak-crypto": "CWE-327",
    "weak-encryption": "CWE-327", "broken-crypto": "CWE-327",
    "broken-cryptography": "CWE-327",
    "weak-hash": "CWE-328", "weak-hashing": "CWE-328",
    "cleartext-transmission": "CWE-319",
    "timing-attack": "CWE-208",
    "sensitive-data-exposure": "CWE-312", "sensitive-data": "CWE-312",
    # web
    "csrf": "CWE-352", "missing-csrf": "CWE-352",
    "missing-csrf-protection": "CWE-352", "csrf-vulnerability": "CWE-352",
    "open-redirect": "CWE-601",
    "clickjacking": "CWE-1021",
    "reverse-tabnabbing": "CWE-1022", "tabnabbing": "CWE-1022",
    "reverse-tabnapping": "CWE-1022",
    "cors-misconfiguration": "CWE-942",
    "missing-security-header": "CWE-693", "missing-security-headers": "CWE-693",
    "security-header": "CWE-693", "security-misconfiguration": "CWE-693",
    "insecure-configuration": "CWE-693",
    # info
    "information-disclosure": "CWE-200", "info-disclosure": "CWE-200",
    "information-leakage": "CWE-200",
    "verbose-error": "CWE-209", "error-disclosure": "CWE-209",
    "improper-error-handling": "CWE-209", "error-handling": "CWE-209",
    "unhandled-error": "CWE-209", "missing-error-handling": "CWE-209",
    "error-suppression": "CWE-209", "silent-error-suppression": "CWE-209",
    # coding practices
    "code-quality": "CWE-710", "bug": "CWE-710", "design-flaw": "CWE-710",
    "broken-response": "CWE-710", "inconsistent-return-type": "CWE-710",
    "dead-code": "CWE-561",
    "null-pointer-dereference": "CWE-476", "null-pointer": "CWE-476",
    "uninitialized-variable": "CWE-457",
}

_SEV_ORDER = [
    Severity.INFORMATIONAL, Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL,
]


def is_known_cwe(cwe: str) -> bool:
    """True for a specific catalog CWE, a family id, or the NONE sentinel."""
    return cwe in CWE_CATALOG or cwe in FAMILIES or cwe == NONE_CWE


def resolve_label(label: str) -> str:
    """Map a free-form reviewer label (or a raw 'CWE-89') to a catalog CWE id.
    Unknown labels resolve to NONE_CWE — never shoehorned."""
    k = (label or "").strip()
    if k.upper().startswith("CWE-"):
        up = k.upper()
        return up if is_known_cwe(up) else NONE_CWE
    return LABEL_TO_CWE.get(k.lower(), NONE_CWE)


def cwe_name(cwe: str) -> str:
    if cwe in CWE_CATALOG:
        return CWE_CATALOG[cwe][0]
    if cwe in FAMILIES:
        return FAMILIES[cwe]
    return "Uncategorized"


def cwe_family(cwe: str) -> str:
    """Family id for a CWE. A family id maps to itself; unknown -> 'uncategorized'."""
    if cwe in CWE_CATALOG:
        return CWE_CATALOG[cwe][1]
    if cwe in FAMILIES:
        return cwe
    return "uncategorized"


def apply_severity_ceiling(cwe: str, severity: Severity) -> Severity:
    """Cap severity for bounded-impact classes; no-op otherwise."""
    entry = CWE_CATALOG.get(cwe)
    if entry is None or entry[2] is None:
        return severity
    ceil = entry[2]
    if _SEV_ORDER.index(severity) > _SEV_ORDER.index(ceil):
        return ceil
    return severity


# The set a model may choose from: specific CWEs (fine) + family ids (coarse
# fallback) + the non-security sentinel.
WORKING_SET: list[str] = sorted(CWE_CATALOG) + sorted(FAMILIES) + [NONE_CWE]
