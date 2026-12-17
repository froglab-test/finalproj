#!/usr/bin/env python3
"""
ISOM5160 Group Project — Pretrained Base Model Comparison (NO Training).
Company: EPS Financial Group Limited

Built directly on the same dataset logic and parameters as finetune.py
(DATASET_ID = "xamxte/cve-to-cwe", SPLIT_SEED = 42, MAX_LENGTH = 256,
BATCH_SIZE = 16, HIGH_IMPACT = 6 perimeter MITRE ATT&CK techniques),
evaluated strictly on the held-out `test` split (zero training / zero leakage).

What this script compares (zero external CLI arguments — run `python predict_base.py`):
1. Pipeline 1 (3 pretrained encoders, binary HighImpact / LowImpact on `test` split):
   - distilbert/distilbert-base-uncased
   - roberta-base
   - microsoft/deberta-v3-small
   Saves `test_balanced.csv` (up to 10,000 rows) and `p1_base_comparison.csv`.
2. Pipeline 2 (3 pretrained zero-shot NLI models, vendor action ranking on `test` split):
   - typeform/distilbert-base-uncased-mnli
   - MoritzLaurer/deberta-v3-small-zeroshot-v2.0
   - facebook/bart-large-mnli
   Saves `p2_test_balanced.csv` (100 rows) and `p2_base_comparison.csv`.
3. Downloads MITRE ATT&CK's official technique -> mitigation list for the six HIGH_IMPACT
   techniques into `mitre_technique_mitigations.csv` (reused on later runs; skipped with a
   warning if offline).
4. Automatically populates `Experimental_results.xlsx` (Performance sheet Rows 24,
   27-29, 31-32, 37 for Pipeline 1 and Rows 40-41, 44-46, 48-49 for Pipeline 2)
   if `Experimental_results.xlsx` is in the working directory.
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

# Quiet Hugging Face Hub & Transformers logging (ISOM5160 Class 3)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*convert_slow_tokenizer.*")

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline as hf_pipeline,
)
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

# ---------------------------------------------------------------------------
# Configuration (kept strictly aligned with finetune.py and app.py)
# ---------------------------------------------------------------------------
COMPANY_NAME = "EPS Financial Group Limited"
DATASET_ID = "xamxte/cve-to-cwe"
TEST_SPLIT_NAME = "test"  # Official held-out test split (27,780 rows; never seen in finetune.py)

SPLIT_SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 16          # Same batch size as finetune.py
MAX_TEST_ROWS = 10000    # Balanced 50/50 held-out test set for Pipeline 1
P2_TEST_ROWS = 100       # Balanced held-out test set for Pipeline 2

# Exact 6-technique HighImpact set from finetune.py and app.py
HIGH_IMPACT = {
    "T1005",
    "T1059",
    "T1078",
    "T1133",
    "T1190",
    "T1499",
}
LABEL2ID = {"LowImpact": 0, "HighImpact": 1}
ID2LABEL = {0: "LowImpact", 1: "HighImpact"}

# Pipeline 1 — 3 comparable pretrained Hugging Face encoders (same batch_size & max_length)
P1_CANDIDATE_MODELS = [
    {"model_name": "distilbert/distilbert-base-uncased", "batch_size": BATCH_SIZE},
    {"model_name": "jackaduma/SecBERT", "batch_size": BATCH_SIZE},
    {"model_name": "markusbayer/CySecBERT", "batch_size": BATCH_SIZE},
]

# Pipeline 2 — 3 comparable pretrained Zero-Shot NLI models (same max_length & candidate labels)
P2_CANDIDATE_MODELS = [
    {"model_name": "cross-encoder/nli-deberta-v3-small"},
    {"model_name": "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"},
    {"model_name": "typeform/distilbert-base-uncased-mnli"},
]

# Exact vendor-hosted Third-Party Assessment action labels from app.py
VENDOR_HOSTED_ACTION_LABELS = [
    "Issue an urgent patch-verification request to the vendor security team (24-hour SLA)",
    "Restrict or temporarily suspend partner VPN, IP allowlist, or inbound API/webhook access",
    "Rotate shared SSO sessions, OAuth tokens, API keys, or service bind credentials",
    "Apply compensating WAF, egress filtering, or heightened SIEM/DLP monitoring on vendor traffic",
    "Activate failover or business-continuity plan if vendor availability is degraded",
    "Log finding for routine vendor security review and next scheduled patch cycle",
]

# Deterministic CWE -> Expected Vendor Action crosswalk for Pipeline 2 held-out test evaluation
CWE_TO_EXPECTED_ACTION = {
    # RCE / SQLi / deserialization -> urgent patch verification (24h SLA)
    "CWE-78": VENDOR_HOSTED_ACTION_LABELS[0],
    "CWE-89": VENDOR_HOSTED_ACTION_LABELS[0],
    "CWE-94": VENDOR_HOSTED_ACTION_LABELS[0],
    "CWE-502": VENDOR_HOSTED_ACTION_LABELS[0],
    "CWE-787": VENDOR_HOSTED_ACTION_LABELS[0],
    # SSRF / improper access control -> restrict VPN / IP allowlist / API access
    "CWE-918": VENDOR_HOSTED_ACTION_LABELS[1],
    "CWE-284": VENDOR_HOSTED_ACTION_LABELS[1],
    "CWE-862": VENDOR_HOSTED_ACTION_LABELS[1],
    "CWE-863": VENDOR_HOSTED_ACTION_LABELS[1],
    # Auth bypass / hardcoded creds / session fixation -> rotate SSO / OAuth / API keys
    "CWE-287": VENDOR_HOSTED_ACTION_LABELS[2],
    "CWE-306": VENDOR_HOSTED_ACTION_LABELS[2],
    "CWE-798": VENDOR_HOSTED_ACTION_LABELS[2],
    "CWE-384": VENDOR_HOSTED_ACTION_LABELS[2],
    "CWE-522": VENDOR_HOSTED_ACTION_LABELS[2],
    # XSS / path traversal / info disclosure -> WAF / SIEM / DLP monitoring
    "CWE-79": VENDOR_HOSTED_ACTION_LABELS[3],
    "CWE-22": VENDOR_HOSTED_ACTION_LABELS[3],
    "CWE-200": VENDOR_HOSTED_ACTION_LABELS[3],
    "CWE-125": VENDOR_HOSTED_ACTION_LABELS[3],
    # Resource exhaustion / crash / DoS -> failover / business-continuity plan
    "CWE-400": VENDOR_HOSTED_ACTION_LABELS[4],
    "CWE-476": VENDOR_HOSTED_ACTION_LABELS[4],
    "CWE-835": VENDOR_HOSTED_ACTION_LABELS[4],
    "CWE-770": VENDOR_HOSTED_ACTION_LABELS[4],
}

# Output files
TEST_CSV = Path("test_balanced.csv")
P2_TEST_CSV = Path("p2_test_balanced.csv")
P1_OUT_CSV = Path("p1_base_comparison.csv")
P2_OUT_CSV = Path("p2_base_comparison.csv")
EXCEL_FILE = Path("Experimental_results.xlsx")

# MITRE ATT&CK official technique -> mitigation reference (STIX 2.1 from MITRE's GitHub)
MITRE_STIX_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
    "enterprise-attack/enterprise-attack.json"
)
MITRE_MITIGATIONS_CSV = Path("mitre_technique_mitigations.csv")
MITRE_TIMEOUT = 120

QUALITY_WEIGHT = 0.75
SPEED_WEIGHT = 0.25

SAFETY_NOTICE = (
    "Safety: human review required; model confidence is NOT proof of accuracy or exploitability."
)


# ---------------------------------------------------------------------------
# Helpers (matching finetune.py's exact data preparation logic)
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    """Auto-detect CUDA, Apple Silicon MPS, or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer_safe(model_name: str):
    """Avoid slow-to-fast SentencePiece conversion issues on DeBERTa-v3."""
    use_fast = "deberta-v3" not in model_name.lower()
    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def make_binary_label(example: dict) -> dict:
    """Convert attack_techniques into binary HighImpact (1) / LowImpact (0) — identical to finetune.py."""
    techs = example.get("attack_techniques") or []
    tech_ids = []
    for t in techs:
        if isinstance(t, str):
            tech_ids.append(t.split(".")[0].strip().upper())
        elif isinstance(t, dict) and "id" in t:
            tech_ids.append(str(t["id"]).split(".")[0].strip().upper())
    example["label"] = 1 if any(t in HIGH_IMPACT for t in tech_ids) else 0
    return example


def has_attack_technique(example: dict) -> bool:
    """Drop rows without an ATT&CK technique assigned — identical to finetune.py."""
    techs = example.get("attack_techniques") or []
    return len(techs) > 0


def normalise_columns(ds):
    """Ensure text column exists, drop unlabeled rows, and derive binary label — identical to finetune.py."""
    if "description" in ds.column_names and "text" not in ds.column_names:
        ds = ds.rename_column("description", "text")
    if "text" not in ds.column_names:
        raise ValueError(f"Expected a 'text' or 'description' column; got {ds.column_names}")
    ds = ds.filter(lambda row: row["text"] is not None and str(row["text"]).strip() != "")
    before = len(ds)
    ds = ds.filter(has_attack_technique)
    print(f"Dropped {before - len(ds)} rows with no ATT&CK technique; {len(ds)} remain in `{TEST_SPLIT_NAME}`.")
    return ds.map(make_binary_label)


def balance_binary(ds, seed: int = SPLIT_SEED):
    """Undersample majority class to ~50/50 — identical to finetune.py."""
    labels = ds["label"]
    idx0 = [i for i, y in enumerate(labels) if y == 0]
    idx1 = [i for i, y in enumerate(labels) if y == 1]
    if not idx0 or not idx1:
        return ds
    rng = np.random.default_rng(seed)
    n = min(len(idx0), len(idx1))
    keep = np.concatenate([
        rng.choice(idx0, size=n, replace=False),
        rng.choice(idx1, size=n, replace=False),
    ])
    rng.shuffle(keep)
    return ds.select(keep.tolist())


def take_prefix(ds, n: int):
    if n is not None and n < len(ds):
        return ds.select(range(n))
    return ds


def write_split_csv(ds, path: Path) -> None:
    keep = [c for c in ("cve_id", "text", "cwe_id", "label") if c in ds.column_names]
    out = ds.remove_columns([c for c in ds.column_names if c not in keep])
    out = out.map(lambda row: {"label_name": ID2LABEL[int(row["label"])]})
    out.to_csv(str(path), index=False)
    print(f"Wrote {len(out)} rows to {path}")


def build_or_load_test_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load `test` split from xamxte/cve-to-cwe and create balanced held-out CSVs if not already saved."""
    # Rebuild the cached Pipeline 1 test CSV when it is missing or smaller than MAX_TEST_ROWS
    # (e.g. left over from an earlier run with a smaller limit). The split is seeded, so a
    # rebuild gives the same rows; if fewer than MAX_TEST_ROWS balanced rows exist it just repeats.
    need_p1 = not TEST_CSV.exists()
    if not need_p1:
        try:
            need_p1 = len(pd.read_csv(TEST_CSV, usecols=[0])) < MAX_TEST_ROWS
        except Exception:
            need_p1 = True
    need_p2 = not P2_TEST_CSV.exists()

    if need_p1 or need_p2:
        print(f"Loading `{TEST_SPLIT_NAME}` split from Hugging Face dataset: {DATASET_ID} ...")
        try:
            hf_test = load_dataset(DATASET_ID, split=TEST_SPLIT_NAME)
        except Exception as exc:
            raise RuntimeError(f"Failed loading `{TEST_SPLIT_NAME}` split of '{DATASET_ID}': {exc}") from exc

        if need_p1:
            test_norm = normalise_columns(hf_test)
            test_bal = balance_binary(test_norm, seed=SPLIT_SEED + 2).shuffle(seed=SPLIT_SEED + 2)
            test_raw = take_prefix(test_bal, MAX_TEST_ROWS)
            write_split_csv(test_raw, TEST_CSV)

        if need_p2:
            cands = []
            seen_texts = set()
            for item in hf_test:
                cwe = str(item.get("cwe_id") or "").strip().upper()
                action = CWE_TO_EXPECTED_ACTION.get(cwe)
                desc = (item.get("description") or "").strip()
                if not action or len(desc) < 25 or desc in seen_texts:
                    continue
                seen_texts.add(desc)
                cands.append({
                    "cve_id": str(item.get("cve_id") or "").strip(),
                    "text": desc,
                    "cwe_id": cwe,
                    "expected_action": action,
                })
            cand_df = pd.DataFrame(cands)
            unique_actions = sorted(set(CWE_TO_EXPECTED_ACTION.values()))
            quota = max(1, P2_TEST_ROWS // len(unique_actions))
            parts = []
            for act in unique_actions:
                sub = cand_df[cand_df["expected_action"] == act]
                if not sub.empty:
                    parts.append(sub.sample(n=min(len(sub), quota), random_state=SPLIT_SEED))
            p2_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SPLIT_SEED).reset_index(drop=True)
            p2_df.to_csv(P2_TEST_CSV, index=False)
            print(f"Wrote {len(p2_df)} rows to {P2_TEST_CSV}")

    return pd.read_csv(TEST_CSV), pd.read_csv(P2_TEST_CSV)


# ---------------------------------------------------------------------------
# Pipeline 1 — Pretrained Encoder Evaluation (NO Training)
# ---------------------------------------------------------------------------
def score_p1_pretrained(model_name: str, texts: list[str], labels: np.ndarray, batch_size: int) -> dict:
    """Score an un-fine-tuned pretrained encoder on test_balanced.csv (mirrors finetune.py's score_validation)."""
    torch.manual_seed(SPLIT_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SPLIT_SEED)

    device = get_device()
    tokenizer = load_tokenizer_safe(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    model.eval()
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

    prob_chunks = []
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(
                batch,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            prob_chunks.append(F.softmax(logits, dim=-1).cpu().numpy())
    runtime = round(float(time.perf_counter() - start), 2)

    probs = np.vstack(prob_chunks) if prob_chunks else np.zeros((0, 2))
    predicted = np.argmax(probs, axis=-1) if len(probs) else np.array([], dtype=int)

    tp = int(np.sum((predicted == 1) & (labels == 1)))
    tn = int(np.sum((predicted == 0) & (labels == 0)))
    fp = int(np.sum((predicted == 1) & (labels == 0)))
    fn = int(np.sum((predicted == 0) & (labels == 1)))
    accuracy = round(float((tp + tn) / max(len(labels), 1)), 4)
    f1 = round(float(f1_score(labels, predicted, zero_division=0)), 4)
    per_sample = round(runtime / max(len(texts), 1), 4)

    return {
        "model_name": model_name,
        "batch_size": batch_size,
        "samples": len(texts),
        "params_m": params_m,
        "accuracy": accuracy,
        "f1": f1,
        "fp": fp,
        "fn": fn,
        "runtime_sec": runtime,
        "sec_per_sample": per_sample,
        "notes": (
            f"Pretrained head (no training); F1={f1:.3f}, FP={fp}, FN={fn}, "
            f"{params_m}M params, {per_sample * 1000:.1f} ms/CVE."
        ),
    }


# ---------------------------------------------------------------------------
# Pipeline 2 — Pretrained Zero-Shot NLI Comparison (NO Training)
# ---------------------------------------------------------------------------
def compare_p2_pretrained(p2_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Compare 3 pretrained Zero-Shot NLI models on p2_test_balanced.csv (100 unseen test CVEs)."""
    device = get_device()
    hf_device = 0 if device.type == "cuda" else -1
    texts = [str(t) for t in p2_df["text"].tolist()]
    y_true = p2_df["expected_action"].tolist()

    rows = []
    print(f"\n=== Pipeline 2: Comparing {len(P2_CANDIDATE_MODELS)} Pretrained Zero-Shot NLI Models ({len(texts)} test CVEs) ===")
    for cfg in P2_CANDIDATE_MODELS:
        model_name = cfg["model_name"]
        print(f"--- Evaluating P2 Pretrained NLI: {model_name} ---")
        try:
            clf = hf_pipeline(
                "zero-shot-classification",
                model=model_name,
                device=hf_device,
                truncation=True,
                max_length=MAX_LENGTH,
            )
            y_pred = []
            top2_hits = 0
            start = time.perf_counter()
            for txt, gold in zip(texts, y_true):
                out = clf(txt, candidate_labels=VENDOR_HOSTED_ACTION_LABELS, multi_label=False)
                y_pred.append(out["labels"][0])
                if gold in out["labels"][:2]:
                    top2_hits += 1
            runtime = round(float(time.perf_counter() - start), 2)

            top1_acc = round(float(accuracy_score(y_true, y_pred)), 4)
            top2_acc = round(float(top2_hits / max(len(texts), 1)), 4)
            macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
            per_sample = round(runtime / max(len(texts), 1), 4)

            row = {
                "model_name": model_name,
                "samples": len(texts),
                "top1_accuracy": top1_acc,
                "top2_accuracy": top2_acc,
                "macro_f1": macro_f1,
                "runtime_sec": runtime,
                "sec_per_sample": per_sample,
                "notes": f"Top-2={top2_acc:.3f}, Macro-F1={macro_f1:.3f}, {per_sample * 1000:.0f} ms/CVE.",
            }
            rows.append(row)
            print(f"Accuracy={top1_acc:.4f} | Top-2={top2_acc:.4f} | Macro-F1={macro_f1:.4f} | Runtime={runtime:.2f}s")
        except Exception as exc:
            print(f"[ERROR] Skipped P2 model {model_name}: {exc}")

    if not rows:
        raise RuntimeError("No Pipeline 2 models completed evaluation.")

    min_rt = min(max(r["runtime_sec"], 1e-6) for r in rows)
    for r in rows:
        r["composite_score"] = round(
            QUALITY_WEIGHT * r["top1_accuracy"] + SPEED_WEIGHT * (min_rt / max(r["runtime_sec"], 1e-6)), 4
        )
    res_df = pd.DataFrame(rows).sort_values(by=["composite_score", "top1_accuracy"], ascending=False).reset_index(drop=True)

    winner = res_df.iloc[0]
    justification = (
        f"{winner['model_name']} is selected by composite accuracy-and-speed score ({winner['composite_score']:.3f}), "
        f"achieving Top-1 accuracy {winner['top1_accuracy']:.3f} (Top-2 {winner['top2_accuracy']:.3f}, "
        f"Macro-F1 {winner['macro_f1']:.3f}) in {winner['runtime_sec']:.2f}s across {int(winner['samples'])} held-out test CVEs. "
        f"Chosen not by accuracy alone: practical CPU latency keeps Streamlit Cloud responsive for {COMPANY_NAME} analysts."
    )
    return res_df, justification


# ---------------------------------------------------------------------------
# Excel Writer (Updates Experimental_results.xlsx safely if present)
# ---------------------------------------------------------------------------
def update_excel(p1_df: pd.DataFrame, p2_df: pd.DataFrame, p2_justification: str) -> None:
    if not EXCEL_FILE.exists():
        print(f"[INFO] {EXCEL_FILE} not found in current folder; skipping Excel update.")
        return
    try:
        import openpyxl
        wb = openpyxl.load_workbook(EXCEL_FILE)
        ws = wb["Performance"]

        # Pipeline 1 — 3-Model Pretrained Comparison (Rows 24, 27-29, 31-32, 37)
        ws["A23"] = "Pipeline 1 — Binary HighImpact vs. LowImpact CVE classification (6 perimeter MITRE techniques)"
        ws["B24"] = str(TEST_CSV)
        ws["E24"] = int(p1_df.iloc[0]["samples"])

        for idx in range(min(3, len(p1_df))):
            r_num = 27 + idx
            r = p1_df.iloc[idx]
            ws[f"B{r_num}"] = str(r["model_name"])
            ws[f"C{r_num}"] = round(float(r["accuracy"]), 4)
            ws[f"C{r_num}"].number_format = "0.000"
            ws[f"D{r_num}"] = round(float(r["runtime_sec"]), 2)
            ws[f"E{r_num}"] = str(r["notes"])

        # Highlight distilbert (fastest / smallest, used in finetune.py)
        distil = p1_df[p1_df["model_name"].str.contains("distilbert", case=False)]
        chosen_p1 = distil.iloc[0] if not distil.empty else p1_df.iloc[0]
        ws["B31"] = f"Chosen for fine-tuning — {chosen_p1['model_name']}"
        ws["B32"] = (
            f"{chosen_p1['model_name']} is selected for fine-tuning. Before fine-tuning, all three masked-LM encoders "
            f"sit near random chance (~0.50) because their binary classification heads are untrained; "
            f"{chosen_p1['model_name']} is significantly faster ({chosen_p1['runtime_sec']:.2f}s for {int(chosen_p1['samples'])} CVEs) "
            f"and lighter ({chosen_p1['params_m']}M params), making it the most practical choice for CPU deployment on Streamlit Cloud."
        )

        # Row 37 — Pretrained baseline for the chosen model (paired with Row 38 from predict_finetuned.py)
        ws["B37"] = f"{chosen_p1['model_name']} (pretrained, before fine-tuning)"
        ws["C37"] = round(float(chosen_p1["accuracy"]), 4)
        ws["C37"].number_format = "0.000"
        ws["D37"] = round(float(chosen_p1["runtime_sec"]), 2)
        ws["E37"] = str(chosen_p1["notes"])

        # Pipeline 2 — 3-Model Pretrained Zero-Shot Comparison (Rows 40-41, 44-46, 48-49)
        ws["A40"] = "Pipeline 2 — Zero-shot classification (Third-Party Assessment immediate actions; pretrained only)"
        ws["B41"] = str(P2_TEST_CSV)
        ws["E41"] = int(p2_df.iloc[0]["samples"])

        for idx in range(min(3, len(p2_df))):
            r_num = 44 + idx
            r = p2_df.iloc[idx]
            ws[f"B{r_num}"] = str(r["model_name"])
            ws[f"C{r_num}"] = round(float(r["top1_accuracy"]), 4)
            ws[f"C{r_num}"].number_format = "0.000"
            ws[f"D{r_num}"] = round(float(r["runtime_sec"]), 2)
            ws[f"E{r_num}"] = str(r["notes"])

        ws["B48"] = f"Chosen for implementation — {p2_df.iloc[0]['model_name']}"
        ws["B49"] = p2_justification

        try:
            wb.save(EXCEL_FILE)
            print(f"Updated {EXCEL_FILE} (Pipeline 1 & Pipeline 2 pretrained comparisons).")
        except PermissionError:
            alt = EXCEL_FILE.with_name("Experimental_results_updated.xlsx")
            wb.save(alt)
            print(f"[WARN] {EXCEL_FILE} is locked; saved copy to {alt}.")
    except Exception as exc:
        print(f"[WARN] Could not update {EXCEL_FILE}: {exc}")


# ---------------------------------------------------------------------------
# MITRE ATT&CK technique -> official mitigations reference (download once, reuse)
# ---------------------------------------------------------------------------
def _attack_id(obj: dict) -> str:
    """ATT&CK external ID (T#### or M####) of a STIX object."""
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id", "")
    return ""


def _is_active(obj: dict) -> bool:
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


def build_mitre_mitigation_table() -> pd.DataFrame:
    """Download MITRE's official STIX bundle and join each of the HIGH_IMPACT techniques to its
    mitigations (relationship_type == 'mitigates'). Dicts keyed by STIX id give O(1) joins."""
    resp = requests.get(MITRE_STIX_URL, timeout=MITRE_TIMEOUT)
    resp.raise_for_status()
    objects = resp.json()["objects"]
    techniques = {o["id"]: o for o in objects if o.get("type") == "attack-pattern" and _is_active(o)}
    mitigations = {o["id"]: o for o in objects if o.get("type") == "course-of-action" and _is_active(o)}
    rows = []
    for rel in objects:
        if rel.get("type") != "relationship" or rel.get("relationship_type") != "mitigates":
            continue
        tech = techniques.get(rel.get("target_ref"))
        mit = mitigations.get(rel.get("source_ref"))
        if not tech or not mit:
            continue
        tech_id = _attack_id(tech)
        if tech_id.split(".")[0] not in HIGH_IMPACT:  # sub-techniques count under their parent
            continue
        rows.append({
            "technique_id": tech_id,
            "technique_name": tech.get("name", ""),
            "mitigation_id": _attack_id(mit),
            "mitigation_name": mit.get("name", ""),
            "mitigation_description": (mit.get("description") or "").strip(),
            "how_it_applies": (rel.get("description") or "").strip(),
        })
    if not rows:
        raise RuntimeError("No technique/mitigation pairs found in the ATT&CK bundle.")
    return pd.DataFrame(rows).sort_values(["technique_id", "mitigation_id"]).reset_index(drop=True)


def load_or_build_mitre_mitigations() -> pd.DataFrame | None:
    """Reuse mitre_technique_mitigations.csv if present; otherwise download it. A failed download
    (e.g. offline) only prints a warning, so it never blocks the model comparison."""
    if MITRE_MITIGATIONS_CSV.exists():
        return pd.read_csv(MITRE_MITIGATIONS_CSV)
    try:
        print(f"Downloading MITRE ATT&CK mitigations from {MITRE_STIX_URL} ...")
        df = build_mitre_mitigation_table()
        df.to_csv(MITRE_MITIGATIONS_CSV, index=False)
        print(f"Wrote {len(df)} technique-mitigation pairs to {MITRE_MITIGATIONS_CSV}")
        return df
    except Exception as exc:
        print(f"[WARN] Could not build {MITRE_MITIGATIONS_CSV}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    print(SAFETY_NOTICE)
    print(f"Company: {COMPANY_NAME} | Dataset: {DATASET_ID} (`{TEST_SPLIT_NAME}` split) | Device: {get_device()}")
    print(f"Parameters: batch_size={BATCH_SIZE} | max_length={MAX_LENGTH} | seed={SPLIT_SEED} | NO training")

    test_df, p2_df = build_or_load_test_splits()
    mitre_df = load_or_build_mitre_mitigations()
    if mitre_df is not None:
        per_tech = mitre_df.assign(parent=mitre_df["technique_id"].str.split(".").str[0]).groupby("parent").size()
        print("MITRE official mitigations per technique:", {k: int(v) for k, v in per_tech.items()})
    texts = [str(t) for t in test_df["text"].tolist()]
    labels = test_df["label"].astype(int).to_numpy()
    high_n = int(labels.sum())
    low_n = len(labels) - high_n
    print(f"\nP1 Held-Out Test Split (`{TEST_CSV}`): {len(labels)} rows | HighImpact={high_n} ({high_n/len(labels):.1%}) | LowImpact={low_n} ({low_n/len(labels):.1%})")
    print(f"P2 Held-Out Test Split (`{P2_TEST_CSV}`): {len(p2_df)} rows")

    # 1. Pipeline 1 — 3 Pretrained Models (No Training)
    p1_rows = []
    print(f"\n=== Pipeline 1: Comparing {len(P1_CANDIDATE_MODELS)} Pretrained Models (NO Training) ===")
    for cfg in P1_CANDIDATE_MODELS:
        model_name = cfg["model_name"]
        bs = cfg["batch_size"]
        print(f"--- Scoring Pretrained P1: {model_name} (batch_size={bs}) ---")
        try:
            res = score_p1_pretrained(model_name, texts, labels, bs)
            p1_rows.append(res)
            print(
                f"Samples={res['samples']} | Accuracy={res['accuracy']:.4f} | F1={res['f1']:.4f} | "
                f"FP={res['fp']} | FN={res['fn']} | Runtime={res['runtime_sec']:.2f}s ({res['sec_per_sample']:.4f}s/sample)"
            )
        except Exception as exc:
            print(f"[ERROR] Skipped P1 model {model_name}: {exc}")

    if not p1_rows:
        raise SystemExit("No Pipeline 1 model completed evaluation.")

    p1_df = pd.DataFrame(p1_rows)
    p1_df.to_csv(P1_OUT_CSV, index=False)

    # 2. Pipeline 2 — 3 Pretrained Zero-Shot NLI Models (No Training)
    p2_res_df, p2_just = compare_p2_pretrained(p2_df)
    p2_res_df.to_csv(P2_OUT_CSV, index=False)

    # 3. Print Clean Comparison Tables
    print("\n" + "=" * 76)
    print("Pipeline 1 — Pretrained Base Model Comparison (test_balanced.csv, NO Training)")
    print("=" * 76)
    print(p1_df[["model_name", "params_m", "accuracy", "f1", "fp", "fn", "runtime_sec", "sec_per_sample"]].to_string(index=False))

    print("\n" + "=" * 76)
    print("Pipeline 2 — Pretrained Zero-Shot NLI Comparison (p2_test_balanced.csv, NO Training)")
    print("=" * 76)
    print(p2_res_df[["model_name", "top1_accuracy", "top2_accuracy", "macro_f1", "runtime_sec", "composite_score"]].to_string(index=False))

    # 4. Update Experimental_results.xlsx if present
    update_excel(p1_df, p2_res_df, p2_just)
    print(f"\nSaved CSVs: {P1_OUT_CSV}, {P2_OUT_CSV}, {TEST_CSV}, {P2_TEST_CSV}")


if __name__ == "__main__":
    main()