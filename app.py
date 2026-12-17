"""
ISOM5160 Group Project — Third-Party Vendor CVE Risk Assessment
Streamlit app following lecture style (url_risk_flags_streamlit_app.py).

Synchronized with finetune.py (binary HighImpact / LowImpact, 6 techniques:
T1005, T1059, T1078, T1133, T1190, T1499).

Input:
- Vendor assessment context (vendor name, criticality tier, ownership track)
- Shodan domain or IP (API key required) to collect exposed services and CVE IDs
- Pasted or uploaded Nmap results (normal text -oN or XML -oX)
- One or many CVE IDs, or a pasted vendor security advisory / CVE description

Pipeline 1 — fine-tuned DistilBERT (FINETUNED_MODEL v2 -> HF_P1_REPO_ID -> local cve_mitre_finetuned/)
  Binary classification: HighImpact / LowImpact against the 6 perimeter MITRE ATT&CK classes.
Pipeline 2 — pretrained typeform/distilbert-base-uncased-mnli (zero-shot NLI)
  Ranks Third-Party Assessment immediate actions tailored to asset ownership:
  buyer-side containment & vendor verification (vendor-hosted) OR patch-gap controls (internal component).

Company: EPS Financial Group Limited 
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from transformers import pipeline

# ---------------------------------------------------------------------------
# Configuration (kept strictly synchronized with finetune.py)
# ---------------------------------------------------------------------------
LOCAL_MODEL_DIR = Path(__file__).with_name("cve_mitre_finetuned")
FINETUNED_MODEL = "froglab-test/distilbert-base-uncased-proj-v2"
# Pretrained DistilBERT MNLI checkpoint for zero-shot ranking of action labels.
# Base distilbert-base-uncased is masked LM only and cannot rank action candidates.
PRETRAINED_MODEL = "typeform/distilbert-base-uncased-mnli"

MAX_LENGTH = 1024
# NVD public limit: 5 requests / 30 s. With an API key: 50 requests / 30 s.
MAX_CVES_NO_KEY = 5
MAX_CVES_WITH_KEY = 50
NVD_SLEEP_NO_KEY = 6.0
NVD_SLEEP_WITH_KEY = 0.6
NVD_WINDOW_DAYS = 120  # Maximum publication date span per NVD API v2.0 query

LABEL2ID = {"LowImpact": 0, "HighImpact": 1}
ID2LABEL = {0: "LowImpact", 1: "HighImpact"}

# EXACT 6-technique set from finetune.py (dict gives O(1) lookup by technique ID)
MITRE_INFO = {
    "T1005": "Data from Local System (Collection) — exposure of configs, keys, tokens, or local data",
    "T1059": "Command and Scripting Interpreter (Execution) — arbitrary OS or script execution",
    "T1078": "Valid Accounts (Initial Access / Persistence) — auth bypass, hardcoded creds, or token hijack",
    "T1133": "External Remote Services (Initial Access / Persistence) — partner VPN, SSH, RDP, or gateway flaws",
    "T1190": "Exploit Public-Facing Application (Initial Access) — exploit on internet-facing web app or API",
    "T1499": "Endpoint Denial of Service (Impact) — service crash, exhaustion, or vendor availability outage",
}
HIGH_IMPACT = set(MITRE_INFO)  # Exact match with finetune.py

# Third-Party Assessment (TPRM) Context Options
OWNERSHIP_VENDOR_HOSTED = "Vendor-Hosted Service \n(For Vendor's Actions)"
OWNERSHIP_INTERNAL_3P = "Internally Deployed 3rd-Party Component \n(For Internal Team Actions)"
OWNERSHIP_OPTIONS = [OWNERSHIP_VENDOR_HOSTED, OWNERSHIP_INTERNAL_3P]

TIER_1 = "Tier 1 — Critical (VPN, core FinTech, or customer PII)"
TIER_2 = "Tier 2 — Standard (SaaS or scoped API)"
TIER_3 = "Tier 3 — Low (public portal / no internal data)"
VENDOR_TIER_OPTIONS = [TIER_1, TIER_2, TIER_3]

# Display wording for the binary model labels (internal labels stay HighImpact / LowImpact).
IMPACT_DISPLAY = {"HighImpact": "Potential Risk", "LowImpact": "Lower Risk"}


def impact_name(label: str) -> str:
    return IMPACT_DISPLAY.get(label, label or "Not scored")


def pct(value) -> str:
    """Format a 0-1 score as xx.xx%."""
    return f"{value * 100:.2f}%" if isinstance(value, (int, float)) else "n/a"

# Pipeline 2 Zero-Shot Action Candidates — tailored to Third-Party Assessment ownership track
VENDOR_HOSTED_ACTION_LABELS = [
    "Issue an urgent patch-verification request to the vendor security team (24-hour SLA)",
    "Restrict or temporarily suspend partner VPN, IP allowlist, or inbound API/webhook access",
    "Rotate shared SSO sessions, OAuth tokens, API keys, or service bind credentials",
    "Apply compensating WAF, egress filtering, or heightened SIEM/DLP monitoring on vendor traffic",
    "Activate failover or business-continuity plan if vendor availability is degraded",
    "Log finding for routine vendor security review and next scheduled patch cycle",
]

INTERNAL_COMPONENT_ACTION_LABELS = [
    "Patch or upgrade the third-party component immediately (emergency change window)",
    "Restrict the exposed component to trusted internal networks or IP allowlists",
    "Disable the vulnerable service, feature, or endpoint until a vendor fix is applied",
    "Apply a temporary WAF virtual-patch signature or configuration workaround",
    "Rotate exposed credentials, TLS keys, or session tokens and audit access logs",
    "Monitor and schedule the third-party update in the next standard patch window",
]

# Deterministic Priority & SLA Matrix keyed by (impact, vendor_tier)
PRIORITY_SLA_MATRIX = {
    ("HighImpact", TIER_1): ("P1 - Critical", "24h SLA"),
    ("HighImpact", TIER_2): ("P2 - High", "72h SLA"),
    ("HighImpact", TIER_3): ("P3 - Medium", "7d SLA"),
    ("LowImpact", TIER_1): ("P3 - Medium", "14d SLA"),
    ("LowImpact", TIER_2): ("P4 - Monitor", "30d / Next Review"),
    ("LowImpact", TIER_3): ("P4 - Monitor", "30d / Next Review"),
}
PRIORITY_RANK = {
    "P1 - Critical": 0,
    "P2 - High": 1,
    "P3 - Medium": 2,
    "P4 - Monitor": 3,
    "Unscored": 4,
}

NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
SHODAN_API = "https://api.shodan.io"
CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.I)
PORT_RE = re.compile(r"^(\d+)/(tcp|udp)\s+open\s+(\S+)\s*(.*)$", re.I)
NVD_CACHE_FILE = Path(__file__).with_name("nvd_cve_cache.json")

CFG_KEYS = {
    "NVD_API_KEY": "cfg_nvd",
    "SHODAN_API_KEY": "cfg_shodan",
    "HF_TOKEN": "cfg_hf",
}


# ---------------------------------------------------------------------------
# Secrets & Model Resolution
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent


def _read_dotenv(path: Path) -> dict:
    """Minimal KEY=VALUE parser (supports comments, quotes and `export`)."""
    values = {}
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:]
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip().strip("\"'")
    except OSError:
        pass
    return values


def _read_local_secrets_toml(path: Path) -> dict:
    """Flat key/value read of <app dir>/.streamlit/secrets.toml (used when Streamlit was started elsewhere)."""
    try:
        import tomllib  # Python 3.11+
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _read_dotenv(path)  # simple `KEY = "value"` lines parse the same way


def secret_lookup(name: str) -> tuple[str | None, str]:
    """Return (value, source). Order: environment, Streamlit secrets, local .env, local secrets.toml."""
    value = os.environ.get(name)
    if value and value.strip():
        return value.strip(), "environment variable"
    try:
        if hasattr(st, "secrets") and name in st.secrets and st.secrets[name]:
            cleaned = str(st.secrets[name]).strip()
            if cleaned:
                return cleaned, "Streamlit secrets"
    except Exception:
        pass
    for path, reader, label in (
        (APP_DIR / ".env", _read_dotenv, ".env file"),
        (APP_DIR / ".streamlit" / "secrets.toml", _read_local_secrets_toml, "local secrets.toml"),
    ):
        val = reader(path).get(name)
        if val and str(val).strip():
            return str(val).strip(), label
    return None, "not set"


def optional_secret(name: str) -> str | None:
    """Return a secret from environment, Streamlit secrets, or local files; None if unset."""
    return secret_lookup(name)[0]


def get_cfg(name: str) -> str | None:
    value = (st.session_state.get(CFG_KEYS[name]) or "").strip()
    return value or optional_secret(name)


def cfg_source(name: str) -> str:
    """Where the active value comes from, for the status display."""
    typed = (st.session_state.get(CFG_KEYS[name]) or "").strip()
    stored, source = secret_lookup(name)
    if typed and typed != stored:
        return "entered in this session"
    return source


def get_hf_token_cfg() -> str | None:
    return get_cfg("HF_TOKEN") or optional_secret("HUGGING_FACE_HUB_TOKEN")


def finetuned_candidates() -> list[tuple[str, str]]:
    """Pipeline 1 model order: FINETUNED_MODEL (v2) first, then HF_P1_REPO_ID, then local folder."""
    candidates = [(FINETUNED_MODEL, f"hub:{FINETUNED_MODEL}")]
    secret_repo = optional_secret("HF_P1_REPO_ID")
    if secret_repo and secret_repo != FINETUNED_MODEL:
        candidates.append((secret_repo, f"hub:{secret_repo}"))
    if LOCAL_MODEL_DIR.is_dir() and (LOCAL_MODEL_DIR / "config.json").is_file():
        candidates.append((str(LOCAL_MODEL_DIR), f"local:{LOCAL_MODEL_DIR.name}/"))
    return candidates


def resolve_finetuned_model() -> tuple[str, str]:
    """Highest-priority Pipeline 1 model (used for display)."""
    return finetuned_candidates()[0]


@st.cache_resource
def load_finetuned(model_id: str, token: str | None = None):
    """Fine-tuned binary DistilBERT: HighImpact / LowImpact."""
    kwargs = {"token": token} if token and not Path(model_id).is_dir() else {}
    return pipeline(
        "text-classification",
        model=model_id,
        device=-1,
        truncation=True,
        max_length=MAX_LENGTH,
        top_k=None,
        **kwargs,
    )


@st.cache_resource
def load_pretrained(token: str | None = None):
    """Pretrained DistilBERT MNLI: rank Third-Party Assessment immediate actions."""
    kwargs = {"token": token} if token else {}
    return pipeline(
        "zero-shot-classification",
        model=PRETRAINED_MODEL,
        device=-1,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Parsing, Cache & External Lookup Helpers
# ---------------------------------------------------------------------------
def is_valid_ip(text: str) -> bool:
    try:
        ipaddress.ip_address((text or "").strip())
        return True
    except ValueError:
        return False


def cve_year(cve_id: str) -> int | None:
    match = re.match(r"CVE-(\d{4})-", cve_id or "", re.I)
    return int(match.group(1)) if match else None


def load_local_cache() -> dict:
    """Local {CVE ID: description} map saved by download_recent_nvd()."""
    try:
        return json.loads(NVD_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def download_recent_nvd(years: int = 1, api_key: str | None = None, progress=None) -> int:
    """Download CVE ID + English description for the last `years` year(s) into local JSON cache."""
    pause = NVD_SLEEP_WITH_KEY if api_key else NVD_SLEEP_NO_KEY
    headers = {"apiKey": api_key} if api_key else {}
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365 * years)
    cache = load_local_cache()
    windows = []
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=NVD_WINDOW_DAYS), end)
        windows.append((cur, nxt))
        cur = nxt

    fmt = "%Y-%m-%dT%H:%M:%S.000"
    for i, (w_start, w_end) in enumerate(windows):
        index = 0
        while True:
            params = {
                "pubStartDate": w_start.strftime(fmt),
                "pubEndDate": w_end.strftime(fmt),
                "resultsPerPage": 2000,
                "startIndex": index,
            }
            resp = None
            for _ in range(4):
                resp = requests.get(NVD_API, params=params, headers=headers, timeout=60)
                if resp.status_code in (403, 429, 503):
                    time.sleep(pause * 2)
                    continue
                break
            if resp is None:
                raise RuntimeError("No response received from NVD API.")
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("vulnerabilities", []):
                cve = item.get("cve", {})
                descs = cve.get("descriptions", [])
                text = next((d["value"] for d in descs if d.get("lang") == "en"), "")
                if cve.get("id") and text:
                    cache[cve["id"].upper()] = text.strip()
            page_size = data.get("resultsPerPage", 0)
            index += page_size
            if index >= data.get("totalResults", 0) or not page_size:
                break
            time.sleep(pause)
        if progress:
            progress((i + 1) / len(windows))
        time.sleep(pause)

    NVD_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
    return len(cache)


def fetch_cve_description(cve_id: str, api_key: str | None = None) -> str | None:
    """Look up one CVE description: local cache first, then the public NVD API v2.0."""
    cve_id = (cve_id or "").strip().upper()
    if not CVE_RE.fullmatch(cve_id):
        return None
    cached = load_local_cache().get(cve_id)
    if cached:
        return cached
    headers = {"apiKey": api_key} if api_key else {}
    try:
        resp = requests.get(NVD_API, params={"cveId": cve_id}, headers=headers, timeout=20)
        if resp.status_code == 429:
            time.sleep(NVD_SLEEP_WITH_KEY if api_key else NVD_SLEEP_NO_KEY)
            resp = requests.get(NVD_API, params={"cveId": cve_id}, headers=headers, timeout=20)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        vulns = resp.json().get("vulnerabilities", [])
        if not vulns:
            return None
        descriptions = vulns[0].get("cve", {}).get("descriptions", [])
        for item in descriptions:
            if item.get("lang") == "en":
                return item.get("value", "").strip()
        return descriptions[0].get("value", "").strip() if descriptions else None
    except Exception as exc:
        st.warning(f"NVD lookup failed for {cve_id}: {exc}")
        return None


def parse_cve_ids(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in CVE_RE.findall(text or ""):
        cve_id = match.upper()
        if cve_id not in seen:
            seen.add(cve_id)
            found.append(cve_id)
    return found


def parse_nmap_text(text: str) -> list[dict]:
    """Attach CVE IDs from Nmap normal output (-oN) to the open port line above them."""
    services: list[dict] = []
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        port = PORT_RE.match(line)
        if port:
            current = {
                "host": "nmap import",
                "port": port.group(1),
                "proto": port.group(2).lower(),
                "product": f"{port.group(3)} {port.group(4)}".strip(),
                "cves": [],
            }
            services.append(current)
            continue
        cves = parse_cve_ids(line)
        if not cves:
            continue
        if current is None:
            current = {
                "host": "nmap import",
                "port": "",
                "proto": "",
                "product": "unassigned",
                "cves": [],
            }
            services.append(current)
        for cve_id in cves:
            if cve_id not in current["cves"]:
                current["cves"].append(cve_id)
    return services


def parse_nmap_xml(text: str) -> list[dict]:
    """Parse Nmap XML (-oX) output, capturing hostname, open ports, product, and vulners CVEs."""
    root = ET.fromstring(text)
    services: list[dict] = []
    for host in root.findall("host"):
        address = host.find("address")
        addr = address.get("addr", "") if address is not None else ""
        hn_el = host.find("hostnames/hostname")
        hostname = hn_el.get("name", "") if hn_el is not None else ""
        host_label = f"{hostname} ({addr})" if hostname and addr else (hostname or addr or "nmap import")

        for port in host.findall("./ports/port"):
            state = port.find("state")
            if state is not None and state.get("state") != "open":
                continue
            service = port.find("service")
            product = ""
            if service is not None:
                product = " ".join(
                    part
                    for part in (
                        service.get("name", ""),
                        service.get("product", ""),
                        service.get("version", ""),
                    )
                    if part
                )
            cves: list[str] = []
            for script in port.findall("script"):
                for cve_id in parse_cve_ids(script.get("output", "")):
                    if cve_id not in cves:
                        cves.append(cve_id)
            services.append({
                "host": host_label,
                "port": port.get("portid", ""),
                "proto": port.get("protocol", ""),
                "product": product or "unknown",
                "cves": cves,
            })
    return services


def parse_nmap(text: str) -> list[dict]:
    stripped = (text or "").lstrip()
    if stripped.startswith("<?xml") or stripped.startswith("<nmaprun"):
        return parse_nmap_xml(text)
    return parse_nmap_text(text)


def shodan_lookup(query: str, api_key: str) -> tuple[str, list[dict], str]:
    """Resolve domain via Shodan DNS if needed, then return (ip, services, org_hint)."""
    query = query.strip()
    ip = query
    if not is_valid_ip(query):
        resp = requests.get(
            f"{SHODAN_API}/dns/resolve",
            params={"hostnames": query, "key": api_key},
            timeout=20,
        )
        resp.raise_for_status()
        ip = (resp.json() or {}).get(query)
        if not ip:
            raise ValueError(f"Shodan could not resolve '{query}'.")

    resp = requests.get(f"{SHODAN_API}/shodan/host/{ip}", params={"key": api_key}, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    org_hint = str(payload.get("org") or payload.get("isp") or "")
    host_display = f"{query} ({payload.get('ip_str', ip)})" if not is_valid_ip(query) else payload.get("ip_str", ip)

    services: list[dict] = []
    for item in payload.get("data", []):
        raw_vulns = item.get("vulns") or {}
        vuln_iter = raw_vulns.keys() if isinstance(raw_vulns, dict) else raw_vulns
        cves = [
            str(cid).upper()
            for cid in vuln_iter
            if CVE_RE.fullmatch(str(cid).upper())
        ]
        product = " ".join(
            part for part in (item.get("product") or "", item.get("version") or "") if part
        ) or (item.get("_shodan", {}) or {}).get("module", "unknown")
        services.append({
            "host": host_display,
            "port": str(item.get("port", "")),
            "proto": item.get("transport") or "tcp",
            "product": product,
            "cves": sorted(set(cves)),
        })
    return payload.get("ip_str", ip), services, org_hint


def service_label(service: dict) -> str:
    port = f"{service['port']}/{service['proto']}" if service.get("port") else "no port"
    return f"{service.get('host', '')} · {port} · {service.get('product') or 'unknown'}"


def as_score_rows(results):
    if isinstance(results, list) and results and isinstance(results[0], list):
        return results[0]
    if isinstance(results, list):
        return results
    return [results]


def classify_impact(clf, text: str) -> tuple[str, float]:
    rows = sorted(as_score_rows(clf(text)), key=lambda item: item["score"], reverse=True)
    top = rows[0]
    label = str(top["label"])
    # Map LABEL_0 / LABEL_1 safely if checkpoint metadata lacks label names
    if label in ("LABEL_0", "LABEL_1"):
        label = ID2LABEL[int(label.split("_")[1])]
    return label, float(top["score"])


def action_labels_for_ownership(ownership: str) -> list[str]:
    if ownership == OWNERSHIP_INTERNAL_3P:
        return INTERNAL_COMPONENT_ACTION_LABELS
    return VENDOR_HOSTED_ACTION_LABELS


def recommend_actions(clf, text: str, ownership: str) -> list[tuple[str, float]]:
    candidates = action_labels_for_ownership(ownership)
    out = clf(text, candidates, multi_label=True)
    ranked = sorted(zip(out["labels"], out["scores"]), key=lambda item: item[1], reverse=True)
    return ranked[:3]


def mitre_lines(label: str) -> list[str]:
    """Explain the binary model's output accurately without claiming per-technique prediction."""
    if label == "HighImpact":
        return [
            f"{tech_id} — {meaning}"
            for tech_id, meaning in MITRE_INFO.items()
        ]
    return [
        "Lower Risk: binary classifier places this description outside the 6 internet-facing / "
        "third-party high-impact techniques ("
        + ", ".join(sorted(HIGH_IMPACT))
        + "). Verify manually if the affected component is critical."
    ]


def assess_third_party_priority(
    impact: str,
    impact_score: float | None,
    vendor_tier: str,
) -> tuple[str, str]:
    """Return (priority_label, sla_window) for analyst triage."""
    if not impact or impact_score is None:
        return "Unscored", "Manual lookup"
    return PRIORITY_SLA_MATRIX.get((impact, vendor_tier), ("P4 - Monitor", "30d / Next Review"))


def build_vendor_verification_note(findings: list[dict], ctx: dict) -> tuple[str, bool]:
    """Build a grounded, non-hallucinated vendor inquiry / management summary & verify every CVE ID."""
    findings = [f for f in findings if f.get("cve_id")]
    vendor_name = ctx["vendor_name"].strip() or "Unnamed Third-Party Vendor"
    tier = ctx["vendor_tier"]
    ownership = ctx["ownership"]
    urgent = [
        f for f in findings
        if f.get("priority") in ("P1 - Critical", "P2 - High")
    ]
    all_cves = [f["cve_id"] for f in findings if f.get("cve_id")]
    header = (
        f"Subject: Security Patch Verification Request — {vendor_name} ({tier})\n\n"
        f"Hello {vendor_name} Security Team,\n\n"
        f"During a third-party external exposure / vulnerability review for EPS Financial Group Limited "
        f"({ownership}), our triage flagged {len(findings)} CVE finding(s), including "
        f"{len(urgent)} P1/P2 item(s) requiring prompt confirmation:\n"
    )
    body_lines = []
    for f in findings:
        cid = f.get("cve_id") or "Pasted advisory"
        svc = service_label(f)
        prio = f.get("priority", "Unscored")
        sla = f.get("sla", "n/a")
        top_act = f["actions"][0][0] if f.get("actions") else "Confirm patch status and exposure"
        body_lines.append(
            f"- {cid} [{prio} | {sla}] on {svc} — Risk assessment: {impact_name(f.get('impact'))}. "
            f"Requested action: {top_act}"
        )
    footer = (
        "\nPlease reply with: "
        "(1) whether the affected version/endpoint is exposed or mitigated, "
        "(2) patch/remediation timeline or compensating controls in place, and "
        "(3) confirmation of any indicators of compromise relevant to EPS Financial Group Limited.\n\n"
        "Note: Generated automatically as a draft for analyst review before sending."
    )
    text = header + "\n".join(body_lines) + "\n" + footer
    verified = all(cid in text for cid in all_cves)
    return text, verified


def findings_from_services(services: list[dict]) -> list[dict]:
    findings: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for service in services:
        cves = service.get("cves") or []
        if not cves:
            findings.append({**service, "cve_id": "", "description": ""})
            continue
        for cve_id in cves:
            key = (service_label(service), cve_id)
            if key in seen:
                continue
            seen.add(key)
            findings.append({**service, "cve_id": cve_id, "description": ""})
    return findings


def load_models_safe(token: str | None):
    """Load both pipelines without crashing the app.

    Returns (impact_clf, action_clf, source_tag). Either classifier is None when it
    cannot be loaded; the reason is shown to the user. Pipeline 1 tries each model in
    `finetuned_candidates()` order (v2 first) and uses the first that loads.
    """
    impact_clf = action_clf = None
    source_tag = ""
    candidates = finetuned_candidates()
    for i, (model_id, tag) in enumerate(candidates):
        try:
            impact_clf = load_finetuned(model_id, token)
            source_tag = tag if i == 0 else f"{tag} (fallback)"
            if i:
                st.warning(f"Using fallback Pipeline 1 model `{model_id}`.")
            break
        except Exception as exc:
            st.error(f"Pipeline 1 could not load `{model_id}`: {exc}")
    if impact_clf is None:
        source_tag = candidates[0][1]
    try:
        action_clf = load_pretrained(token)
    except Exception as exc:
        st.error(f"Pipeline 2 could not load `{PRETRAINED_MODEL}`: {exc}")
        st.warning("Impact will still be scored, but recommended actions are unavailable.")
    return impact_clf, action_clf, source_tag


def enrich_and_score(
    findings: list[dict],
    token: str | None,
    nvd_api_key: str | None,
    ownership: str,
) -> list[dict]:
    impact_clf, action_clf, source_tag = load_models_safe(token)
    if impact_clf is None:
        for finding in findings:
            finding.update({
                "impact": "", "impact_score": None, "actions": [],
                "p1_source": source_tag, "model_error": True,
            })
        st.error("Pipeline 1 is unavailable, so no CVEs were scored. Check the model name, network access or HF token in Configurations, then re-run.")
        return findings
    for finding in findings:
        finding.pop("model_error", None)  # clear a flag left by an earlier failed attempt
    scored: list[dict] = []

    looked_up = 0
    skipped = 0
    pause = NVD_SLEEP_WITH_KEY if nvd_api_key else NVD_SLEEP_NO_KEY
    max_cves = MAX_CVES_WITH_KEY if nvd_api_key else MAX_CVES_NO_KEY
    local = load_local_cache()

    for finding in findings:
        text = finding.get("description") or ""
        if finding.get("cve_id") and not text and finding["cve_id"] in local:
            text = local[finding["cve_id"]]
            finding["description"] = text
        if finding.get("cve_id") and not text:
            if looked_up >= max_cves:
                skipped += 1
                finding.update({"impact": "", "impact_score": None, "actions": [], "p1_source": source_tag})
                scored.append(finding)
                continue
            if looked_up:
                time.sleep(pause)
            text = fetch_cve_description(finding["cve_id"], nvd_api_key) or ""
            looked_up += 1
            finding["description"] = text
        if not text:
            finding.update({"impact": "", "impact_score": None, "actions": [], "p1_source": source_tag})
            scored.append(finding)
            continue

        try:
            label, score = classify_impact(impact_clf, text)
        except Exception as exc:
            st.warning(f"Pipeline 1 failed on {finding.get('cve_id') or 'pasted text'}: {exc}")
            finding.update({"impact": "", "impact_score": None, "actions": [], "p1_source": source_tag})
            scored.append(finding)
            continue
        finding["impact"] = label
        finding["impact_score"] = score
        finding["actions"] = []
        if action_clf is not None:
            try:
                finding["actions"] = recommend_actions(action_clf, text, ownership)
            except Exception as exc:
                st.warning(f"Pipeline 2 failed on {finding.get('cve_id') or 'pasted text'}: {exc}")
        finding["action_track"] = ownership
        finding["p1_source"] = source_tag
        scored.append(finding)

    if skipped:
        limit_name = "50 per 30 seconds (API key)" if nvd_api_key else "5 per 30 seconds (no API key)"
        st.warning(
            f"Stopped after {looked_up} NVD lookups ({limit_name}). "
            f"{skipped} CVE(s) were not looked up."
        )
    return scored


def group_by_year(findings: list[dict]) -> dict:
    """{year: [findings]} newest first. Entries without a CVE ID go under None."""
    groups: dict = {}
    for f in findings:
        groups.setdefault(cve_year(f.get("cve_id")), []).append(f)
    years = sorted((y for y in groups if y is not None), reverse=True)
    ordered = {y: groups[y] for y in years}
    if None in groups:
        ordered[None] = groups[None]
    return ordered


def sort_by_priority(findings: list[dict]) -> list[dict]:
    """Sort by priority (P1 -> P4 -> Unscored), then highest impact score first."""
    return sorted(
        findings,
        key=lambda f: (
            PRIORITY_RANK.get(f.get("priority", "Unscored"), 4),
            -(f.get("impact_score") or 0.0),
        ),
    )


# ---------------------------------------------------------------------------
# UI Context & Rendering
# ---------------------------------------------------------------------------
def get_assessment_context() -> dict:
    return {
        "vendor_name": (st.session_state.get("tp_vendor_name") or "").strip(),
        "vendor_tier": st.session_state.get("tp_vendor_tier", TIER_1),
        "ownership": st.session_state.get("tp_ownership", OWNERSHIP_VENDOR_HOSTED),
    }


def render_sidebar():
    with st.sidebar:
        st.header("Third-Party Vendor Information")
        st.text_input(
            "Vendor / Supplier Name",
            key="tp_vendor_name",
            placeholder="e.g., Amazon Web Services, Microsoft, etc.",
        )
        st.selectbox(
            "Vendor Criticality / Access Tier",
            VENDOR_TIER_OPTIONS,
            index=0,
            key="tp_vendor_tier",
            help="Drives deterministic Priority & SLA escalation based on Criticality.",
        )
        st.radio(
            "Asset Ownership Track",
            OWNERSHIP_OPTIONS,
            index=0,
            key="tp_ownership",
            help="Tailors Pipeline 2's zero-shot action ranking.",
        )
        st.divider()
        model_id, source_tag = resolve_finetuned_model()
        st.caption(f"Pipeline 1: `{source_tag}`")
        st.caption(f"Pipeline 2: `{PRETRAINED_MODEL}`")
        st.caption("Authoritative HIGH_IMPACT set matches `finetune.py` (6 techniques).")


def render_results(findings: list[dict], ctx: dict, export_key: str):
    enriched = []
    for f in findings:
        item = dict(f)
        prio, sla = assess_third_party_priority(
            item.get("impact", ""),
            item.get("impact_score"),
            ctx["vendor_tier"],
        )
        item["priority"] = prio
        item["sla"] = sla
        enriched.append(item)

    enriched = sort_by_priority(enriched)
    high = sum(1 for f in enriched if f.get("impact") == "HighImpact")
    p1_cnt = sum(1 for f in enriched if f.get("priority") == "P1 - Critical")
    p2_cnt = sum(1 for f in enriched if f.get("priority") == "P2 - High")
    cve_count = sum(1 for f in enriched if f.get("cve_id"))
    vendor_lbl = ctx["vendor_name"] or "Unnamed Third-Party Vendor"

    # Overall Vendor Risk Scorecard Banner
    if p1_cnt > 0:
        st.error(f"OVERALL VENDOR RATING: CRITICAL — {vendor_lbl} ({p1_cnt} P1, {p2_cnt} P2)")
    elif p2_cnt > 0:
        st.warning(f"OVERALL VENDOR RATING: HIGH — {vendor_lbl} ({p2_cnt} P2)")
    elif high > 0 or any(f.get("priority") == "P3 - Medium" for f in enriched):
        st.info(f"OVERALL VENDOR RATING: MEDIUM — {vendor_lbl} ({high} Potential Risk)")
    else:
        st.success(f"OVERALL VENDOR RATING: LOW / MONITOR — {vendor_lbl}")

    stale_track = any(
        f.get("action_track") and f.get("action_track") != ctx["ownership"]
        for f in enriched
    )
    if stale_track:
        st.caption(
            "Ownership track changed after scoring — re-run Analyse to re-rank Pipeline 2 actions for the new track."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CVEs", cve_count)
    c2.metric("Potential Risk", high)
    c3.metric("P1 - Critical", p1_cnt)
    c4.metric("P2 - High", p2_cnt)

    # Readable Summary Table + CSV Export
    table_rows = []
    for f in enriched:
        score = f.get("impact_score")
        top_action = f["actions"][0][0] if f.get("actions") else "Manual lookup / review needed"
        table_rows.append({
            "CVE ID": f.get("cve_id") or "Pasted advisory",
            "Service / Port": service_label(f),
            "Priority (SLA)": f"{f['priority']} ({f['sla']})",
            "Risk Assessment (Confidence)": f"{impact_name(f.get('impact'))} ({pct(score)})" if isinstance(score, float) else "Not scored",
            "Top P2 Immediate Action": top_action,
        })
    df = pd.DataFrame(table_rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    safe_vendor = re.sub(r"[^a-zA-Z0-9_-]+", "_", vendor_lbl).strip("_") or "vendor"
    st.download_button(
        label="Export Third-Party Assessment CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"{safe_vendor}_tpra_{export_key}.csv",
        mime="text/csv",
        key=f"dl_csv_{export_key}",
    )

    if any(f.get("cve_id") for f in enriched):
        draft_text, is_verified = build_vendor_verification_note(enriched, ctx)
        with st.expander(f"Vendor Verification Inquiry Draft (All CVE IDs verified: {is_verified})"):
            # The key includes a hash of the text, so the box is rebuilt whenever the vendor name,
            # tier, track or findings change. A fixed key would keep the first draft forever.
            st.text_area(
                "Copy for email / ticketing escalation (human review required before sending)",
                value=draft_text,
                height=220,
                key=f"draft_{export_key}_{hashlib.md5(draft_text.encode('utf-8')).hexdigest()[:10]}",
            )

    for finding in enriched:
        if not finding.get("cve_id") and not finding.get("description"):
            st.write(f"{service_label(finding)} — no CVEs reported.")
            continue
        title = finding.get("cve_id") or "Pasted description"
        impact = impact_name(finding.get("impact"))
        score = finding.get("impact_score")
        score_text = pct(score)
        icon = {"P1 - Critical": "🔴", "P2 - High": "🟠", "P3 - Medium": "🟡", "P4 - Monitor": "🟢"}.get(
            finding["priority"], "⚪"
        )
        with st.expander(
            f"{icon} {finding['priority']} ({finding['sla']}) | {title} — {impact} ({score_text}) · {service_label(finding)}"
        ):
            if finding.get("description"):
                st.caption(finding["description"][:800])
            st.markdown(f"**Confidence:** {score_text}")
            st.markdown("**Pipeline 1 (fine-tuned binary) — associated MITRE Potential Risk set**")
            st.caption(
                "Note: the binary classifier predicts Potential Risk vs. Lower Risk overall (not an individual Txxxx ID). "
                "T1499 (availability/DoS) is part of the set, so confirm whether the flaw enables compromise or outage."
            )
            for line in mitre_lines(finding.get("impact", "")):
                st.write(f"- {line}")
            st.markdown(f"**Pipeline 2 (pretrained MNLI) — top actions ({finding.get('action_track') or ctx['ownership']})**")
            if finding.get("actions"):
                for action, action_score in finding["actions"]:
                    st.write(f"- {action} ({pct(action_score)})")
            else:
                st.write("- No description to score.")


def score_group(rows: list[dict], ctx: dict):
    with st.spinner("Scoring CVEs with fine-tuned Pipeline 1 and zero-shot Pipeline 2..."):
        enrich_and_score(rows, get_hf_token_cfg(), get_cfg("NVD_API_KEY"), ctx["ownership"])
    for row in rows:
        # A CVE whose description could not be fetched (NVD cap or lookup failure) stays pending
        # so the Analyse button can retry it, instead of being listed as analysed but unscored.
        unscored_cve = bool(row.get("cve_id")) and not row.get("impact")
        if not row.get("model_error") and not unscored_cve:
            row["analysed"] = True


def run_pipeline(findings: list[dict], result_key: str, ctx: dict):
    """Group by CVE year; auto-analyse the newest year and defer older years to button click."""
    groups = group_by_year(findings)
    years = [y for y in groups if y is not None]
    recent = years[0] if years else None
    to_score = list(groups.get(recent, [])) + [
        f for f in groups.get(None, []) if f.get("description")
    ]
    if to_score:
        score_group(to_score, ctx)
    st.session_state[result_key] = {"findings": findings, "recent": recent}


def show_saved_results(result_key: str, ctx: dict):
    saved = st.session_state.get(result_key)
    if not saved:
        return
    groups = group_by_year(saved["findings"])
    total = sum(1 for f in saved["findings"] if f.get("cve_id"))
    st.caption(
        f"{total} CVE(s) across {len([y for y in groups if y is not None])} year group(s). "
        f"Most recent year ({saved['recent']}) is analysed automatically; older years run on demand."
    )
    for year, rows in groups.items():
        pending = [f for f in rows if not f.get("analysed") and (f.get("cve_id") or f.get("description"))]
        done = [f for f in rows if f.get("analysed")]
        label = "No CVE ID" if year is None else str(year)
        if done:
            st.subheader(f"{label} — CVE Impact Analysed (For most recent year)")
            render_results(done, ctx, f"{result_key}_{label}")
        if pending:
            with st.expander(f"{label} — {len(pending)} CVE(s) not analysed", expanded=not done):
                st.write(", ".join(sorted({f["cve_id"] for f in pending if f.get("cve_id")})) or "—")
                if st.button(f"Analyse {label} ({len(pending)})", key=f"{result_key}_an_{label}"):
                    score_group(pending, ctx)
                    st.rerun()
        if not done and not pending:
            for f in rows:
                st.write(f"{service_label(f)} — no CVEs reported.")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
def tab_domain_ip(ctx: dict):
    st.subheader("External Vendor Perimeter / Domain & IP Assessment")
    source = st.radio("Discovery source", ["Shodan domain / IP", "Nmap results"], horizontal=True)

    if source == "Shodan domain / IP":
        st.markdown(
            "**Instructions:** enter a vendor domain or IPv4/IPv6 address. The app resolves it via Shodan, "
            "collects exposed services and reported CVEs, groups them by year, and runs dual-pipeline third-party triage. "
            "Set a Shodan API key in **Configurations**. Only assess hosts you own or have written authorization to evaluate."
        )
        st.code("www.badssl.com\n8.8.8.8", language="text")
        query = st.text_input("Vendor domain or IP", placeholder="www.badssl.com")
        if st.button("Retrieve and assess vendor", type="primary", disabled=not query.strip(), key="go_shodan"):
            key = get_cfg("SHODAN_API_KEY")
            if not key:
                st.error("Set a Shodan API key in the Configurations tab first.")
            else:
                try:
                    with st.spinner(f"Querying Shodan for {query.strip()}..."):
                        ip, services, org_hint = shodan_lookup(query.strip(), key)
                    hint = f" · Org/ISP: {org_hint}" if org_hint else ""
                    st.success(f"Shodan host {ip}: {len(services)} open service(s){hint}.")
                    if not ctx["vendor_name"]:
                        ctx["vendor_name"] = org_hint or query.strip()
                    run_pipeline(findings_from_services(services), "res_tab1", ctx)
                except Exception as exc:
                    st.error(f"Shodan lookup failed: {exc}")
    else:
        st.markdown(
            "**Instructions:** upload or paste authorized Nmap output with service detection and the `vulners` script "
            "(XML `-oX` or normal text `-oN`). Only scan hosts you own or have permission to scan "
            "(`scanme.nmap.org` is provided for testing)."
        )
        st.code(
            "# XML output (recommended)\n"
            "nmap -sV --script vulners -oX scan.xml scanme.nmap.org\n\n"
            "# Normal text output, top 1000 ports\n"
            "nmap -sV --version-intensity 5 --script vulners -oN scan.txt scanme.nmap.org",
            language="bash",
        )
        uploaded = st.file_uploader("Nmap text or XML file", type=["txt", "nmap", "xml"])
        pasted = st.text_area("Or paste Nmap output", height=180)
        nmap_text = pasted
        if uploaded is not None:
            nmap_text = uploaded.getvalue().decode("utf-8", errors="replace")
        if st.button("Import and assess", type="primary", disabled=not (nmap_text or "").strip(), key="go_nmap"):
            try:
                services = parse_nmap(nmap_text)
            except ET.ParseError as exc:
                st.error(f"Could not parse Nmap XML: {exc}")
                services = []
            if not services:
                st.warning("No open services found. Paste valid Nmap text or XML output.")
            else:
                run_pipeline(findings_from_services(services), "res_tab1", ctx)
    show_saved_results("res_tab1", ctx)


def tab_cve_check(ctx: dict):
    st.subheader("Vendor Advisory / CVE IDs & Description Assessment")
    st.markdown(
        "Paste one or more CVE IDs from a vendor security bulletin or SBOM (descriptions are fetched from the local "
        "NVD cache first, then NVD API v2.0), or paste a single raw vulnerability description."
    )
    raw = st.text_area(
        "CVE IDs or vulnerability description",
        height=160,
        placeholder="CVE-2026-12345\nCVE-2025-23456\n\nOr paste one vendor advisory description.",
    )
    if st.button("Assess CVEs / Advisory", type="primary", disabled=not raw.strip(), key="go_cve"):
        cve_ids = parse_cve_ids(raw)
        if cve_ids:
            findings = [
                {
                    "host": ctx["vendor_name"] or "vendor advisory",
                    "port": "",
                    "proto": "",
                    "product": "advisory / SBOM list",
                    "cve_id": cve_id,
                    "description": "",
                }
                for cve_id in cve_ids
            ]
        else:
            findings = [
                {
                    "host": ctx["vendor_name"] or "vendor advisory",
                    "port": "",
                    "proto": "",
                    "product": "pasted description",
                    "cve_id": "",
                    "description": raw.strip(),
                }
            ]
        run_pipeline(findings, "res_tab2", ctx)
    show_saved_results("res_tab2", ctx)


def tab_config():
    st.subheader("Configurations & Model Status")
    st.caption(
        "Keys are loaded automatically from (in order): environment variables, Streamlit secrets "
        "(`.streamlit/secrets.toml` or Cloud Secrets), a local `.env` file, or `.streamlit/secrets.toml` next to this script. "
        "Anything typed here applies to this browser session only and is never written to disk."
    )
    for name, state_key in CFG_KEYS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = optional_secret(name) or ""

    st.text_input(
        "NVD API key (optional)",
        type="password",
        key=CFG_KEYS["NVD_API_KEY"],
        help="Without key: 5 req/30s (6s wait). With key: 50 req/30s (0.6s wait). https://nvd.nist.gov/developers/request-an-api-key",
    )
    st.text_input(
        "Shodan API key (required for Domain/IP lookups)",
        type="password",
        key=CFG_KEYS["SHODAN_API_KEY"],
        help="https://account.shodan.io",
    )
    st.text_input(
        "Hugging Face token (optional, private models only)",
        type="password",
        key=CFG_KEYS["HF_TOKEN"],
        help="https://huggingface.co/settings/tokens",
    )

    model_id, source_tag = resolve_finetuned_model()
    st.markdown("**Runtime Status**")
    st.write(f"- NVD API key: {'set (fast mode)' if get_cfg('NVD_API_KEY') else 'not set (slow mode)'} — {cfg_source('NVD_API_KEY')}")
    st.write(f"- Shodan API key: {'set' if get_cfg('SHODAN_API_KEY') else 'not set'} — {cfg_source('SHODAN_API_KEY')}")
    st.write(f"- Hugging Face token: {'set' if get_hf_token_cfg() else 'not set'} — {cfg_source('HF_TOKEN')}")
    st.write(f"- Active Pipeline 1 (fine-tuned binary): `{model_id}` (`{source_tag}`)")
    st.write(f"- Active Pipeline 2 (pretrained zero-shot MNLI): `{PRETRAINED_MODEL}`")
    st.write(f"- Synchronized `HIGH_IMPACT` MITRE set (matches `finetune.py`): `{', '.join(sorted(HIGH_IMPACT))}`")

    st.divider()
    st.markdown("**Local NVD CVE cache (recent 1 year)**")
    st.write(f"{len(load_local_cache()):,} CVE descriptions cached in `{NVD_CACHE_FILE.name}`.")
    if st.button("Download recent 1 year of NVD CVE IDs and descriptions"):
        bar = st.progress(0.0)
        try:
            total = download_recent_nvd(1, get_cfg("NVD_API_KEY"), bar.progress)
            st.success(f"Saved {total:,} CVEs to {NVD_CACHE_FILE.name}.")
        except Exception as exc:
            st.error(f"NVD download failed: {exc}")


DEV_TEST_SPLIT = "test"
DEV_DATASET_ID = "xamxte/cve-to-cwe"
DEV_SPLIT_SEED = 42
DEV_DEFAULT_ROWS = 1000
DEV_MAX_ROWS = 10000
DEV_BATCH_SIZE = 16


def binary_label_from_techniques(techniques) -> int | None:
    """Same rule as finetune.py: 1 = HighImpact if any listed technique is in HIGH_IMPACT,
    0 = LowImpact, None = no ATT&CK technique assigned (row is dropped, not treated as LowImpact)."""
    if not techniques:
        return None
    ids = []
    for t in techniques:
        if isinstance(t, str):
            ids.append(t.split(".")[0])
        elif isinstance(t, dict) and "id" in t:
            ids.append(str(t["id"]).split(".")[0])
    return 1 if any(i in HIGH_IMPACT for i in ids) else 0


def build_dev_test_set(n_rows: int) -> list[dict]:
    """Load the held-out `test` split and return up to n_rows rows balanced 50/50."""
    from datasets import load_dataset  # imported here so the other tabs work without it
    import random

    ds = load_dataset(DEV_DATASET_ID, split=DEV_TEST_SPLIT)
    cols = ds.column_names
    text_col = "description" if "description" in cols else "text"
    high, low = [], []
    for row in ds:
        text = (row.get(text_col) or "").strip()
        label = binary_label_from_techniques(row.get("attack_techniques"))
        if not text or label is None:
            continue
        item = {"cve_id": row.get("cve_id", ""), "text": text, "label": label}
        (high if label == 1 else low).append(item)
    rng = random.Random(DEV_SPLIT_SEED)
    rng.shuffle(high)
    rng.shuffle(low)
    per_class = min(len(high), len(low), n_rows // 2)
    rows = high[:per_class] + low[:per_class]
    rng.shuffle(rows)
    return rows


def run_dev_validation(n_rows: int, token: str | None, progress=None) -> dict:
    rows = build_dev_test_set(n_rows)
    if not rows:
        raise RuntimeError("No usable rows found in the test split.")
    impact_clf, _, source_tag = load_models_safe(token)
    if impact_clf is None:
        raise RuntimeError("Pipeline 1 could not be loaded.")
    preds, scores = [], []
    start = time.perf_counter()
    for i in range(0, len(rows), DEV_BATCH_SIZE):
        batch = [r["text"] for r in rows[i:i + DEV_BATCH_SIZE]]
        for out in impact_clf(batch):
            top = max(as_score_rows(out), key=lambda item: item["score"])
            label = str(top["label"])
            if label in ("LABEL_0", "LABEL_1"):
                label = ID2LABEL[int(label.split("_")[1])]
            preds.append(LABEL2ID.get(label, 0))
            scores.append(float(top["score"]))
        if progress:
            progress(min(1.0, (i + DEV_BATCH_SIZE) / len(rows)))
    runtime = time.perf_counter() - start

    tp = sum(1 for r, p in zip(rows, preds) if r["label"] == 1 and p == 1)
    tn = sum(1 for r, p in zip(rows, preds) if r["label"] == 0 and p == 0)
    fp = sum(1 for r, p in zip(rows, preds) if r["label"] == 0 and p == 1)
    fn = sum(1 for r, p in zip(rows, preds) if r["label"] == 1 and p == 0)
    total = len(rows)
    def result_row(r, p, s):
        return {
            "CVE ID": r["cve_id"],
            "Actual": impact_name(ID2LABEL[r["label"]]),
            "Predicted": impact_name(ID2LABEL[p]),
            "Confidence": pct(s),
            "Description": r["text"][:200],
        }

    wrong = [result_row(r, p, s) for r, p, s in zip(rows, preds, scores) if r["label"] != p]
    matched = [result_row(r, p, s) for r, p, s in zip(rows, preds, scores) if r["label"] == p]
    return {
        "model": source_tag, "samples": total, "accuracy": (tp + tn) / total,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "runtime": runtime, "per_sample": runtime / total, "errors": wrong, "matches": matched,
    }


def tab_dev_check():
    st.subheader("DEV Checking Only — Pipeline 1 validation on the `test` split")
    st.caption(
        f"Developer check, not part of the business workflow. Loads the held-out `{DEV_TEST_SPLIT}` split of "
        f"`{DEV_DATASET_ID}`, labels it with the same HIGH_IMPACT rule as `finetune.py`, balances it 50/50, "
        "and scores it with Pipeline 1. First run downloads the dataset."
    )
    n_rows = st.number_input(
        "Samples (balanced 50/50)", min_value=10, max_value=DEV_MAX_ROWS,
        value=DEV_DEFAULT_ROWS, step=10, key="dev_rows",
        help="The balanced set is limited by the smaller class, so the actual count may be lower.",
    )
    if st.button("Run validation", type="primary", key="go_dev"):
        bar = st.progress(0.0)
        try:
            with st.spinner("Loading test split and scoring with Pipeline 1..."):
                st.session_state["dev_result"] = run_dev_validation(
                    int(n_rows), get_hf_token_cfg(), bar.progress
                )
        except ImportError:
            st.error("The `datasets` package is required for this tab. Add `datasets` to requirements.txt.")
        except Exception as exc:
            st.error(f"Validation failed: {exc}")
    res = st.session_state.get("dev_result")
    if not res:
        return
    st.success(f"Accuracy: {pct(res['accuracy'])} on {res['samples']:,} test samples ({res['model']})")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", pct(res["accuracy"]))
    c2.metric("Samples", f"{res['samples']:,}")
    st.write(f"Runtime: {res['runtime']:.2f}s ({res['per_sample'] * 1000:.1f} ms per CVE)")
    st.markdown("**Confusion matrix** (rows = actual, columns = predicted)")
    st.dataframe(
        pd.DataFrame(
            [[res["tp"], res["fn"]], [res["fp"], res["tn"]]],
            index=["Actual Potential Risk", "Actual Lower Risk"],
            columns=["Predicted Potential Risk", "Predicted Lower Risk"],
        ),
        use_container_width=True,
    )
    with st.expander(f"Matched CVEs — prediction equals actual ({len(res['matches'])})"):
        if res["matches"]:
            st.dataframe(pd.DataFrame(res["matches"]), use_container_width=True, hide_index=True)
        else:
            st.write("None.")
    with st.expander(f"Misclassified CVEs ({len(res['errors'])})"):
        if res["errors"]:
            st.dataframe(pd.DataFrame(res["errors"]), use_container_width=True, hide_index=True)
        else:
            st.write("None.")


def main():
    st.set_page_config(page_title="EPS Financial Group Limited  — Third-Party CVE Risk Assessment", layout="wide")
    st.title("Third-Party Vendor CVE Risk Assessment")
    st.caption("EPS Financial Group Limited · External Attack Surface & Supply-Chain Triage · ISOM5160")
    st.info(
        "The Vendor Risk Assessment is based on the CVE description and estimates MITRE ATT&CK techniques against external-facing services, including T1005, T1059, T1078, T1133, T1190 and T1499. "
        "Model confidence is not proof of accuracy or exploitability."
    )

    for name, state_key in CFG_KEYS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = optional_secret(name) or ""

    render_sidebar()
    ctx = get_assessment_context()

    t1, t2, t3, t4 = st.tabs(
        ["Domain / IP Assessment", "Vendor Advisory & CVE Check", "Configurations", "DEV Checking Only"]
    )
    with t1:
        tab_domain_ip(ctx)
    with t2:
        tab_cve_check(ctx)
    with t3:
        tab_config()
    with t4:
        tab_dev_check()

    st.divider()
    st.markdown(
        "**Analysis Alignment:** Potential Risk maps the CVE description to the 6-technique "
        "internet-facing / third-party MITRE ATT&CK set: "
        + ", ".join(f"{tid} ({MITRE_INFO[tid].split(' (')[0]})" for tid in sorted(HIGH_IMPACT))
        + ". Other mapped techniques are Lower Risk."
    )

if __name__ == "__main__":
    main()